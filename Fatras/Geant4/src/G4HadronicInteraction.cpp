// This file is part of the ACTS project.
//
// Copyright (C) 2016 CERN for the benefit of the ACTS project
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "ActsFatras/Geant4/G4HadronicInteraction.hpp"

#include "Acts/Definitions/Algebra.hpp"
#include "Acts/Definitions/PdgParticle.hpp"
#include "Acts/Material/Material.hpp"
#include "ActsFatras/EventData/Barcode.hpp"
#include "ActsFatras/EventData/GenerationProcess.hpp"
#include "ActsFatras/Geant4/DummyDetectorConstruction.hpp"
#include "ActsFatras/Geant4/PDGtoG4Converter.hpp"

#include "G4CascadeInterface.hh"
#include "G4DynamicParticle.hh"
#include "G4HadFinalState.hh"
#include "G4HadProjectile.hh"
#include "G4HadSecondary.hh"
#include "G4ProcessManager.hh"
#include "G4GenericIon.hh"
#include "G4NucleiProperties.hh"
#include "G4Nucleus.hh"
#include "G4ParticleDefinition.hh"
#include "G4ParticleTable.hh"
#include "G4PhysListFactory.hh"
#include "G4RunManager.hh"
#include "G4RunManagerKernel.hh"
#include "G4ThreeVector.hh"
#include "G4VModularPhysicsList.hh"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

/// Acts momenta are in GeV, Geant4 momenta in MeV.
constexpr double kActsToG4Momentum = 1000.;

/// Energy ceiling of the cascade, in MeV.
constexpr double kMaxCascadeEnergy = 20. * 1000.;

/// Geant4 hadronic models mutate global tables, for example the ion table when
/// a cascade creates a residual nucleus, and are not thread safe. Athena runs
/// several worker threads, so the whole Geant4 section is serialised.
std::mutex& g4Mutex() {
  static std::mutex m;
  return m;
}

/// Absolute PDG ids of the hadrons Geant4 models describe here.
const std::set<int>& hadronPdgIds() {
  static const std::set<int> ids = {
      111,   211,   321,   310,   130,   2212,  2112,  311,   3222,
      3212,  3112,  3122,  3312,  3322,  3334,  411,   421,   431,
      4122,  4212,  4232,  4132,  4222,  4322,  4332,  221,   331,
      223,   213,   313,   323,   10213, 10223, 10313, 10323,
  };
  return ids;
}

/// Whether the absolute PDG id describes a hadron.
bool isHadron(int absPdg) {
  if (absPdg <= 0) {
    return false;
  }
  if (hadronPdgIds().count(absPdg) != 0) {
    return true;
  }
  // Light nuclei carry the 10LZZZAAAI encoding.
  return absPdg >= 1000000000;
}

/// Always-on bookkeeping, so a job states what the model did instead of the
/// reader trusting that it was reached. Atomics because worker threads share it.
struct Counters {
  std::atomic<unsigned long> arming{0};
  std::atomic<unsigned long> armRejected{0};
  std::atomic<unsigned long> vacuum{0};
  std::atomic<unsigned long> rejected{0};
  std::atomic<unsigned long> noDefinition{0};
  std::atomic<unsigned long> noSecondaries{0};
  std::atomic<unsigned long> interactions{0};
  std::atomic<unsigned long> secondaries{0};
  std::atomic<unsigned long> disabledSkips{0};
  std::atomic<unsigned long> ionProjectiles{0};
  // Energy and momentum balance. Plain doubles because every write happens
  // inside the Geant4 section under g4Mutex; the exit handler reads them after
  // the workers are done.
  double energyIn{0.};    // MeV, summed over cascades
  double energyOut{0.};   // MeV, summed over cascades
  double worstDeviation{0.};  // max |Eout - Ein| / Ein over cascades
  double momentumResidual{0.};  // MeV, max |sum p_out - p_in| over cascades
  unsigned long energyViolations{0};  // cascades off by more than five percent
  unsigned long diagnosed{0};         // cascades printed in full, capped
  std::atomic<unsigned long> evenetCascades{0};   // final states from the pool
  std::atomic<unsigned long> evenetFallbacks{0};  // cells without a pool row,
                                                  // or rows the ledger refused
  std::atomic<unsigned long> evenetNoCell{0};     // interaction cell not in the pool
  std::atomic<unsigned long> evenetNoTokens{0};   // pool row carries no token
  std::atomic<unsigned long> evenetNoLights{0};   // every token is the residual
  std::atomic<unsigned long> evenetBadResidual{0};  // residual (A, Z) off the chart
  std::atomic<unsigned long> evenetNoMass{0};     // residual outside the Geant4 table
  std::atomic<unsigned long> evenetNoRoot{0};     // no scale closes the ledger
};

Counters& counters() {
  static Counters c;
  static const bool registered = []() {
    std::atexit([]() {
      const Counters& s = counters();
      std::printf(
          "[ActsFatrasG4] interaction points=%lu interactions=%lu secondaries=%lu "
          "disabled skips=%lu | vacuum=%lu rejected=%lu no definition=%lu "
          "no secondaries=%lu ion as projectile=%lu\n",
          s.arming.load(), s.interactions.load(), s.secondaries.load(),
          s.disabledSkips.load(), s.vacuum.load(), s.rejected.load(),
          s.noDefinition.load(), s.noSecondaries.load(),
          s.ionProjectiles.load());
      std::printf(
          "[ActsFatrasG4] total energy in=%.2f GeV (target included) out=%.2f GeV ratio=%.4f "
          "worst deviation=%.3f over 5%%=%lu | momentum residual max=%.1f MeV\n",
          s.energyIn / 1000., s.energyOut / 1000.,
          s.energyIn > 0. ? s.energyOut / s.energyIn : 0., s.worstDeviation,
          s.energyViolations, s.momentumResidual);
      const unsigned long refused = s.evenetNoTokens.load() +
                                    s.evenetNoLights.load() +
                                    s.evenetBadResidual.load() +
                                    s.evenetNoMass.load() + s.evenetNoRoot.load();
      std::printf(
          "[ActsFatrasG4] eveNet cascades=%lu fallback=%lu "
          "(no cell=%lu ledger=%lu: tokens=%lu lights=%lu residual=%lu mass=%lu root=%lu)\n",
          s.evenetCascades.load(), s.evenetFallbacks.load(),
          s.evenetNoCell.load(), refused, s.evenetNoTokens.load(),
          s.evenetNoLights.load(), s.evenetBadResidual.load(),
          s.evenetNoMass.load(), s.evenetNoRoot.load());
      std::fflush(stdout);
    });
    return true;
  }();
  (void)registered;
  return c;
}

/// Setting ACTS_FATRAS_G4_DISABLE makes the model a no-op. The same events then
/// give a control sample, so the effect of the hadronic final states is measured.
bool interactionDisabled() {
  static const bool disabled = std::getenv("ACTS_FATRAS_G4_DISABLE") != nullptr;
  return disabled;
}

}  // namespace

namespace ActsFatras {

namespace detail {

void countArm(bool canInteract) {
  if (canInteract) {
    ++counters().arming;
  } else {
    ++counters().armRejected;
  }
}

void countRun(int outcome) {
  switch (outcome) {
    case 0:
      ++counters().vacuum;
      break;
    case 1:
      ++counters().rejected;
      break;
    case 2:
      ++counters().noDefinition;
      break;
    case 3:
      ++counters().noSecondaries;
      break;
    case 4:
      ++counters().interactions;
      break;
    default:
      break;
  }
}

}  // namespace detail

namespace detail {

/// Per-thread Geant4 pipeline: the converter, the cascade and the one-time
/// initialisation. Geant4 objects are not shareable across threads, and the
/// model itself is copy-constructed per propagation, so the state lives here
/// instead of in the model.
struct G4HadronicPipeline {
  std::unique_ptr<PDGtoG4Converter> converter;
  std::unique_ptr<G4CascadeInterface> cascade;
  bool initialised = false;

  void initialise() {
    if (initialised) {
      return;
    }

#ifndef ACTS_FATRAS_GEANT4_HOST_GEANT4
    // Geant4 refuses particle table access before a physics list exists. The
    // host may already own the kernel, and creating another one raises
    // G4Exception Run0002, so require both to be absent and build once.
    static std::once_flag bootstrapOnce;
    if (G4RunManager::GetRunManager() == nullptr &&
        G4RunManagerKernel::GetRunManagerKernel() == nullptr) {
      std::call_once(bootstrapOnce, []() {
        if (G4RunManager::GetRunManager() != nullptr) {
          return;
        }
        auto* runManager = new G4RunManager();
        runManager->SetUserInitialization(new DummyDetectorConstruction());
        G4PhysListFactory factory;
        G4VModularPhysicsList* physicsList =
            factory.GetReferencePhysList("FTFP_BERT");
        if (physicsList != nullptr) {
          runManager->SetUserInitialization(physicsList);
        }
        runManager->Initialize();
      });
    }
#endif

    converter = std::make_unique<PDGtoG4Converter>();
    // The string model is not built here. G4FTFModel needs the parton and
    // diquark definitions that only a physics list inserts, so the Bertini
    // cascade covers the whole range up to its energy ceiling.
    cascade = std::make_unique<G4CascadeInterface>();

    // G4IonTable::CreateIon refuses to build a nuclear fragment until
    // GenericIon exists, is registered, and has a process manager; the cascade
    // then dereferences the null fragment and faults. A standalone physics list
    // builds it, Athena does not. Serialised, because several worker threads
    // reach this at once and the loser hit a fatal already-registered error.
    static std::once_flag genericIonOnce;
    std::call_once(genericIonOnce, []() {
      G4ParticleDefinition* ion = G4GenericIon::GenericIon();
      if (ion != nullptr && ion->GetProcessManager() == nullptr) {
        ion->SetProcessManager(new G4ProcessManager(ion));
      }
      G4cout << "[ActsFatrasG4] GenericIon id="
             << (ion != nullptr ? ion->GetParticleDefinitionID() : -999)
             << " manager="
             << (ion != nullptr && ion->GetProcessManager() != nullptr)
             << G4endl;
    });

    initialised = true;
  }
};

/// Per-cascade dataset dump for the hadronic generative surrogate. Enabled with
/// ACTS_FATRAS_G4_DUMP=<directory>; one text row per successful cascade, all
/// energies and momenta in MeV. The header row names the columns; a child is
/// five tokens, pdg px py pz E.
struct CascadeDumpSink {
  std::ofstream out;
  bool enabled = false;
  std::size_t rows = 0;

  CascadeDumpSink() {
    const char* dir = std::getenv("ACTS_FATRAS_G4_DUMP");
    if (dir == nullptr || dir[0] == '\0') {
      return;
    }
    const std::string path = std::string(dir) + "/cascades_" +
                             std::to_string(static_cast<long>(::getpid())) +
                             ".txt";
    out.open(path);
    if (!out) {
      std::fprintf(stderr, "[ActsFatrasG4] cannot open %s for the cascade dump\n",
                   path.c_str());
      return;
    }
    out << "# pdg_in p_in A Z n e_in e_out px_in py_in pz_in px_out py_out pz_out"
           " | per child pdg px py pz E\n";
    enabled = true;
  }
};

CascadeDumpSink& cascadeDump() {
  static CascadeDumpSink* const sink = new CascadeDumpSink();
  // The sink is heap allocated and never destroyed, so the ofstream buffer has
  // to be flushed by an exit handler; otherwise the last rows of a process are
  // lost and the final line is left truncated.
  static const bool registered = []() {
    std::atexit([]() {
      CascadeDumpSink& s = cascadeDump();
      if (s.enabled) {
        s.out.flush();
      }
    });
    return true;
  }();
  (void)registered;
  return *sink;
}

void dumpCascade(int pdgIn, double pIn, int A, int Z, double eIn, double eOut,
                 double pxIn, double pyIn, double pzIn, double pxOut,
                 double pyOut, double pzOut,
                 const std::vector<std::array<double, 5>>& kids) {
  CascadeDumpSink& sink = cascadeDump();
  if (!sink.enabled) {
    return;
  }
  std::ofstream& o = sink.out;
  o << pdgIn << ' ' << pIn << ' ' << A << ' ' << Z << ' ' << kids.size() << ' '
    << eIn << ' ' << eOut << ' ' << pxIn << ' ' << pyIn << ' ' << pzIn << ' '
    << pxOut << ' ' << pyOut << ' ' << pzOut;
  for (const auto& k : kids) {
    o << ' ' << static_cast<long>(k[0]) << ' ' << k[1] << ' ' << k[2] << ' '
      << k[3] << ' ' << k[4];
  }
  o << '\n';
  if ((++sink.rows % 4096) == 0) {
    o.flush();
  }
}

/// One EveNet cascade as drawn for a condition cell: seven tokens per child,
/// energy, pt, eta, phi, pdg category, charge and remnant flag.
struct EvenetCascade {
  std::vector<std::array<double, 7>> tokens;
};

/// Pool of EveNet cascades keyed by projectile, target mass number, target
/// charge and the log10 kinetic energy bin. Loaded once from the file named by
/// ACTS_FATRAS_EVENET_TABLE; a cell without a row falls back to Geant4.
struct EvenetPool {
  bool enabled{false};
  double binWidth{0.5};
  std::map<std::array<int, 4>, std::vector<EvenetCascade>> cells;
  std::atomic<unsigned long> served{0};
};

EvenetPool& evenetPool() {
  static EvenetPool* const pool = []() {
    auto* loaded = new EvenetPool();
    const char* path = std::getenv("ACTS_FATRAS_EVENET_TABLE");
    if (path == nullptr || path[0] == '\0') {
      return loaded;
    }
    std::ifstream in(path);
    if (!in) {
      std::fprintf(stderr, "[ActsFatrasG4] cannot open the EveNet pool %s\n", path);
      return loaded;
    }
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty()) {
        continue;
      }
      if (line[0] == '#') {
        std::istringstream header(line.substr(1));
        std::string word;
        while (header >> word) {
          if (word == "binwidth") {
            header >> loaded->binWidth;
          }
        }
        continue;
      }
      std::istringstream row(line);
      int pdgIn = 0;
      int massNumber = 0;
      int atomicNumber = 0;
      int bin = 0;
      int n = 0;
      if (!(row >> pdgIn >> massNumber >> atomicNumber >> bin >> n) || n <= 0) {
        continue;
      }
      EvenetCascade cascade;
      cascade.tokens.reserve(static_cast<std::size_t>(n));
      for (int k = 0; k < n; ++k) {
        std::array<double, 7> token{};
        if (!(row >> token[0] >> token[1] >> token[2] >> token[3] >> token[4] >>
              token[5] >> token[6])) {
          break;
        }
        cascade.tokens.push_back(token);
      }
      if (!cascade.tokens.empty()) {
        loaded->cells[{pdgIn, massNumber, atomicNumber, bin}].push_back(
            std::move(cascade));
      }
    }
    loaded->enabled = !loaded->cells.empty();
    return loaded;
  }();
  return *pool;
}

/// Mean nucleon mass in GeV, fallback when a nucleus is outside the Geant4
/// nuclear mass table.
constexpr double kMeanNucleonMass = 0.9315;

/// Largest mass number and atomic number the Geant4 nuclear mass table lookup
/// accepts. The caller falls back to the mean nucleon mass outside this box.
constexpr int kMaxNuclearMassNumber = 300;
constexpr int kMaxNuclearCharge = 120;

/// Geant4 nuclear mass in GeV for (A, Z), zero for a nuclide outside the table
/// or for an impossible (A, Z).
double g4NuclearMassGeV(int a, int z) {
  if (a < 1 || a > kMaxNuclearMassNumber || z < 1 || z > kMaxNuclearCharge ||
      z > a) {
    return 0.;
  }
  return G4NucleiProperties::GetNuclearMass(a, z) / kActsToG4Momentum;
}

/// Child of one EveNet cascade, momenta in GeV.
struct EvenetChild {
  int pdg{0};
  double mass{0.};
  double charge{0.};
  double px{0.};
  double py{0.};
  double pz{0.};
};

/// Inverse of the log1p preprocessing the pool stores in the energy and pt
/// columns. The guard keeps a corrupt value finite.
double tokenToGeV(double value) {
  return std::expm1(std::max(value, -40.));
}

/// Decodes one token set into children. A token carries a species category, a
/// charge and a mass number. Category 1 is an ion with mass number A from
/// feature 6 and a fallback to 2Z, category 2 with a charge is a kaon, any
/// other charged token is a pion, and a neutral token is a pion zero.
std::vector<EvenetChild> decodeEvenetTokens(
    const std::vector<std::array<double, 7>>& tokens, int massNumber) {
  std::vector<EvenetChild> kids;
  kids.reserve(tokens.size());
  for (const auto& token : tokens) {
    const double pt = tokenToGeV(token[1]);
    const double eta = token[2];
    const double phi = token[3];
    const int category = static_cast<int>(std::lround(token[4]));
    const int q = static_cast<int>(std::lround(token[5]));
    const int aToken = static_cast<int>(std::lround(token[6]));
    EvenetChild child;
    if (category == 1) {
      const int z = std::max(1, q);
      const int a = aToken > 0 ? aToken : 2 * z;
      child.pdg = 1000000000 + z * 10000 + a * 10;
      // Geant4 nuclear mass of the ion in GeV, the mass the Geant4 cascade
      // path uses (MeV -> GeV). The mean nucleon mass stands in outside the
      // nuclear mass table.
      child.mass = g4NuclearMassGeV(a, z);
      if (!(child.mass > 0.)) {
        child.mass = a * kMeanNucleonMass;
      }
      child.charge = static_cast<double>(z);
    } else if (category == 2 && q != 0) {
      child.pdg = q > 0 ? 321 : -321;
      child.mass = 0.49368;
      child.charge = q > 0 ? 1. : -1.;
    } else if (q != 0) {
      child.pdg = q > 0 ? 211 : -211;
      child.mass = 0.13957;
      child.charge = q > 0 ? 1. : -1.;
    } else {
      child.pdg = 111;
      child.mass = 0.13498;
      child.charge = 0.;
    }
    child.px = pt * std::cos(phi);
    child.py = pt * std::sin(phi);
    child.pz = pt * std::sinh(eta);
    if (!std::isfinite(child.px) || !std::isfinite(child.py) ||
        !std::isfinite(child.pz)) {
      continue;
    }
    kids.push_back(child);
  }
  return kids;
}

/// Baryon number of a decoded child, ions by their mass number.
int baryonNumber(int pdg) {
  const int a = std::abs(pdg);
  if (a >= 1000000000) {
    return (a / 10) % 1000;
  }
  return (a == 2212 || a == 2112) ? 1 : 0;
}

/// Rotates every child momentum so the summed momentum lies along the
/// projectile direction. No rotation when the sum is already aligned or
/// vanishes.
void alignToProjectile(std::vector<EvenetChild>& kids, double pxIn, double pyIn,
                       double pzIn) {
  double sx = 0.;
  double sy = 0.;
  double sz = 0.;
  for (const EvenetChild& kid : kids) {
    sx += kid.px;
    sy += kid.py;
    sz += kid.pz;
  }
  const double sn = std::sqrt(sx * sx + sy * sy + sz * sz);
  const double pn = std::sqrt(pxIn * pxIn + pyIn * pyIn + pzIn * pzIn);
  if (!(sn > 1e-12) || !(pn > 1e-12)) {
    return;
  }
  const double ux = sx / sn;
  const double uy = sy / sn;
  const double uz = sz / sn;
  const double vx = pxIn / pn;
  const double vy = pyIn / pn;
  const double vz = pzIn / pn;
  const double cosA = std::clamp(ux * vx + uy * vy + uz * vz, -1., 1.);
  if (cosA > 1. - 1e-12) {
    return;
  }
  double kx = uy * vz - uz * vy;
  double ky = uz * vx - ux * vz;
  double kz = ux * vy - uy * vx;
  double kn = std::sqrt(kx * kx + ky * ky + kz * kz);
  if (kn < 1e-12) {
    // Antiparallel, rotate by pi about an axis perpendicular to u.
    const double ex = std::abs(ux) < 0.9 ? 1. : 0.;
    const double ey = (ex == 0. && std::abs(uy) < 0.9) ? 1. : 0.;
    const double ez = (ex == 0. && ey == 0.) ? 1. : 0.;
    kx = uy * ez - uz * ey;
    ky = uz * ex - ux * ez;
    kz = ux * ey - uy * ex;
    kn = std::sqrt(kx * kx + ky * ky + kz * kz);
    if (kn < 1e-12) {
      return;
    }
  }
  kx /= kn;
  ky /= kn;
  kz /= kn;
  const double sinA = std::sqrt(std::max(0., 1. - cosA * cosA));
  for (EvenetChild& kid : kids) {
    const double vdotk = kid.px * kx + kid.py * ky + kid.pz * kz;
    const double cx = ky * kid.pz - kz * kid.py;
    const double cy = kz * kid.px - kx * kid.pz;
    const double cz = kx * kid.py - ky * kid.px;
    kid.px = kid.px * cosA + cx * sinA + kx * vdotk * (1. - cosA);
    kid.py = kid.py * cosA + cy * sinA + ky * vdotk * (1. - cosA);
    kid.pz = kid.pz * cosA + cz * sinA + kz * vdotk * (1. - cosA);
  }
}

/// Builds the Fatras children of one EveNet cascade with the ledger closed by
/// construction. The heaviest ion token, or a new residual nucleus when the
/// cascade carries none, takes the charge, the baryon number and the momentum
/// the light children leave, and the light momenta are scaled by one factor
/// so that the summed energy equals the projectile energy plus the target
/// mass. Returns zero when no on-shell residual can carry the balance, and
/// the caller then falls back to Geant4.
std::size_t serveEvenetCascade(const EvenetCascade& cascade, Particle& particle,
                               std::vector<Particle>& generated, int massNumber,
                               int atomicNumber) {
  std::vector<EvenetChild> kids = decodeEvenetTokens(cascade.tokens, massNumber);
  if (kids.empty()) {
    ++counters().evenetNoTokens;
    return 0;
  }
  const double momentum = particle.absoluteMomentum();
  const double projectileMass = particle.mass();
  const double pxIn = momentum * particle.direction().x();
  const double pyIn = momentum * particle.direction().y();
  const double pzIn = momentum * particle.direction().z();
  const double eProjectile =
      std::sqrt(momentum * momentum + projectileMass * projectileMass);
  // Target nucleus mass from the Geant4 nuclear mass table, the value the
  // Geant4 cascade path books (MeV -> GeV).
  const double g4TargetMass = g4NuclearMassGeV(massNumber, atomicNumber);
  const double targetMass =
      g4TargetMass > 0. ? g4TargetMass : massNumber * kMeanNucleonMass;
  const double totalIn = eProjectile + targetMass;

  // Put the whole momentum balance on the projectile axis.
  alignToProjectile(kids, pxIn, pyIn, pzIn);

  // Residual nucleus candidate, the heaviest ion token when there is one.
  int heaviest = -1;
  for (std::size_t i = 0; i < kids.size(); ++i) {
    if (kids[i].charge > 1.5 &&
        (heaviest < 0 || kids[i].mass > kids[static_cast<std::size_t>(heaviest)].mass)) {
      heaviest = static_cast<int>(i);
    }
  }
  const int projectileBaryon =
      baryonNumber(static_cast<int>(particle.pdg()));
  int residualBaryon = massNumber + projectileBaryon;
  double residualCharge =
      static_cast<double>(atomicNumber) + particle.charge();
  for (std::size_t i = 0; i < kids.size(); ++i) {
    if (static_cast<int>(i) == heaviest) {
      continue;
    }
    residualBaryon -= baryonNumber(kids[i].pdg);
    residualCharge -= kids[i].charge;
  }
  const int residualA = residualBaryon;
  const int residualZ = static_cast<int>(std::lround(residualCharge));
  std::vector<EvenetChild> lights;
  lights.reserve(kids.size());
  for (std::size_t i = 0; i < kids.size(); ++i) {
    if (static_cast<int>(i) != heaviest) {
      lights.push_back(kids[i]);
    }
  }
  if (lights.empty()) {
    ++counters().evenetNoLights;
    return 0;
  }
  if (residualA < 1 || residualZ < 1 || residualZ > residualA) {
    ++counters().evenetBadResidual;
    return 0;
  }
  const double residualMass = g4NuclearMassGeV(residualA, residualZ);
  if (!(residualMass > 0.)) {
    ++counters().evenetNoMass;
    return 0;
  }

  // Momentum the light children leave for the residual nucleus at scale s.
  double sx = 0.;
  double sy = 0.;
  double sz = 0.;
  for (const EvenetChild& kid : lights) {
    sx += kid.px;
    sy += kid.py;
    sz += kid.pz;
  }
  const auto residualMomentum = [&](double s, double& rx, double& ry, double& rz) {
    rx = pxIn - s * sx;
    ry = pyIn - s * sy;
    rz = pzIn - s * sz;
    return std::sqrt(rx * rx + ry * ry + rz * rz);
  };
  const auto ledger = [&](double s) {
    double sum = 0.;
    for (const EvenetChild& kid : lights) {
      const double p2 = kid.px * kid.px + kid.py * kid.py + kid.pz * kid.pz;
      sum += std::sqrt(s * s * p2 + kid.mass * kid.mass);
    }
    double rx = 0.;
    double ry = 0.;
    double rz = 0.;
    const double pr = residualMomentum(s, rx, ry, rz);
    sum += std::sqrt(residualMass * residualMass + pr * pr);
    return sum - totalIn;
  };
  double lo = 0.;
  double hi = 1.;
  double fLo = ledger(lo);
  if (!(fLo < 0.)) {
    ++counters().evenetNoRoot;
    return 0;
  }
  while (ledger(hi) < 0. && hi < 1e6) {
    hi *= 2.;
  }
  if (!(ledger(hi) >= 0.)) {
    ++counters().evenetNoRoot;
    return 0;
  }
  for (int iteration = 0; iteration < 60; ++iteration) {
    const double mid = 0.5 * (lo + hi);
    if (ledger(mid) < 0.) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const double scale = 0.5 * (lo + hi);
  double resX = 0.;
  double resY = 0.;
  double resZ = 0.;
  const double resP = residualMomentum(scale, resX, resY, resZ);

  const Acts::Vector4 position = particle.fourPosition();
  std::size_t count = 0;
  double energyOut = 0.;
  double pOutX = 0.;
  double pOutY = 0.;
  double pOutZ = 0.;
  for (const EvenetChild& kid : lights) {
    const double px = scale * kid.px;
    const double py = scale * kid.py;
    const double pz = scale * kid.pz;
    const double p = std::sqrt(px * px + py * py + pz * pz);
    if (!(p > 0.) || !std::isfinite(p)) {
      continue;
    }
    Particle child(particle.particleId().makeDescendant(count),
                   static_cast<Acts::PdgParticle>(kid.pdg));
    child.setPosition4(position);
    child.setDirection(px / p, py / p, pz / p);
    child.setAbsoluteMomentum(p);
    child.setMass(kid.mass);
    child.setCharge(kid.charge);
    child.setProcess(GenerationProcess::eNuclearInteraction);
    generated.push_back(child);
    energyOut += std::sqrt(p * p + kid.mass * kid.mass);
    pOutX += px;
    pOutY += py;
    pOutZ += pz;
    ++count;
  }
  Particle nucleus(
      particle.particleId().makeDescendant(count),
      static_cast<Acts::PdgParticle>(1000000000 + residualZ * 10000 + residualA * 10));
  nucleus.setPosition4(position);
  if (resP > 0.) {
    nucleus.setDirection(resX / resP, resY / resP, resZ / resP);
  } else {
    nucleus.setDirection(0., 0., 1.);
  }
  nucleus.setAbsoluteMomentum(resP);
  nucleus.setMass(residualMass);
  nucleus.setCharge(static_cast<double>(residualZ));
  nucleus.setProcess(GenerationProcess::eNuclearInteraction);
  generated.push_back(nucleus);
  energyOut += std::sqrt(residualMass * residualMass + resP * resP);
  pOutX += resX;
  pOutY += resY;
  pOutZ += resZ;
  ++count;
  if (count == 0) {
    ++counters().evenetNoLights;
    return 0;
  }

  Counters& c = counters();
  c.energyIn += totalIn;
  c.energyOut += energyOut;
  const double deviation =
      totalIn > 0. ? std::abs(energyOut - totalIn) / totalIn : 0.;
  if (deviation > c.worstDeviation) {
    c.worstDeviation = deviation;
  }
  if (deviation > 0.05) {
    ++c.energyViolations;
  }
  const double rx = pOutX - pxIn;
  const double ry = pOutY - pyIn;
  const double rz = pOutZ - pzIn;
  const double residual = std::sqrt(rx * rx + ry * ry + rz * rz);
  if (residual > c.momentumResidual) {
    c.momentumResidual = residual;
  }
  return count;
}

}  // namespace detail

G4HadronicInteraction::G4HadronicInteraction()
    : G4HadronicInteraction(Config{}) {}

G4HadronicInteraction::G4HadronicInteraction(Config config) : m_cfg(config) {}

G4HadronicInteraction::~G4HadronicInteraction() = default;

bool G4HadronicInteraction::canInteract(const Particle& particle) const {
  const int absPdg = std::abs(static_cast<int>(particle.pdg()));
  if (!isHadron(absPdg)) {
    return false;
  }
  const double momentum = particle.absoluteMomentum();
  const double mass = particle.mass();
  const double kinetic = std::sqrt(momentum * momentum + mass * mass) - mass;
  return kinetic > m_cfg.energyThreshold;
}

bool G4HadronicInteraction::interact(const Acts::MaterialSlab& slab,
                                     Particle& particle,
                                     std::vector<Particle>& generated) const {
  if (slab.isVacuum()) {
    detail::countRun(0);
    return false;
  }
  if (!canInteract(particle)) {
    detail::countRun(1);
    return false;
  }
  if (interactionDisabled()) {
    ++counters().disabledSkips;
    return false;
  }

  // A nuclear fragment handed back by an earlier cascade can come round again as
  // a projectile. The Bertini interface is not written for that, so those points
  // are left to Fatras and counted here rather than silently changing physics.
  if (std::abs(static_cast<long>(particle.pdg())) >= 1000000000L) {
    ++counters().ionProjectiles;
    return false;
  }

  const Acts::Material& material = slab.material();
  const int atomicNumber = static_cast<int>(std::lround(material.Z()));
  const int massNumber = static_cast<int>(std::lround(material.Ar()));
  if (atomicNumber < 1 || massNumber < 1) {
    detail::countRun(1);
    return false;
  }

  // EveNet surrogate final state where the pool carries the interaction cell.
  if (detail::evenetPool().enabled) {
    detail::EvenetPool& pool = detail::evenetPool();
    const int pdgIn = static_cast<int>(particle.pdg());
    const double pProjectile = particle.absoluteMomentum();
    const double mProjectile = particle.mass();
    const double kineticGeV =
        std::sqrt(pProjectile * pProjectile + mProjectile * mProjectile) -
        mProjectile;
    const int bin = static_cast<int>(
        std::floor(std::log10(std::max(kineticGeV, 1e-3)) / pool.binWidth));
    const auto cell = pool.cells.find({pdgIn, massNumber, atomicNumber, bin});
    if (cell != pool.cells.end() && !cell->second.empty()) {
      const unsigned long pick = pool.served.fetch_add(1);
      const detail::EvenetCascade& cascade =
          cell->second[pick % cell->second.size()];
      if (detail::serveEvenetCascade(cascade, particle, generated, massNumber, atomicNumber) > 0) {
        ++counters().evenetCascades;
        particle.setAbsoluteMomentum(0.);
        particle.killParticle(SimulationOutcome::KilledInteraction);
        detail::countRun(4);
        return true;
      }
    } else {
      ++counters().evenetNoCell;
    }
    ++counters().evenetFallbacks;
  }

  // Serialise the whole Geant4 section across worker threads.
  const std::lock_guard<std::mutex> g4Lock(g4Mutex());

  // One model chain for the process. Every Geant4 call in this file runs under
  // g4Mutex, so a per-thread chain buys no parallelism and only duplicates
  // Geant4 state, and its destruction from a worker thread walked registries
  // the host kernel owns. That is what made the multithreaded job die at
  // teardown. Heap allocated and never deleted on purpose: Geant4 outlives
  // anything this translation unit controls, and the process exits right after.
  static detail::G4HadronicPipeline* const pipeline = new detail::G4HadronicPipeline();
  detail::G4HadronicPipeline* impl = pipeline;
  impl->initialise();

  G4ParticleDefinition* definition =
      impl->converter->getParticleDefinition(particle.pdg());
  if (definition == nullptr) {
    detail::countRun(2);
    return false;
  }

  const G4double momentum = particle.absoluteMomentum() * kActsToG4Momentum;
  const G4double mass = definition->GetPDGMass();
  const G4double kinetic = std::sqrt(momentum * momentum + mass * mass) - mass;
  if (kinetic <= 0. || kinetic > kMaxCascadeEnergy) {
    detail::countRun(1);
    return false;
  }

  const Acts::Vector3& direction = particle.direction();
  G4ThreeVector g4Direction(direction.x(), direction.y(), direction.z());
  if (g4Direction.mag2() <= 0.) {
    detail::countRun(1);
    return false;
  }
  g4Direction = g4Direction.unit();

  G4DynamicParticle dynamic(definition, g4Direction, kinetic);
  G4HadProjectile projectile(dynamic);
  G4Nucleus target(massNumber, atomicNumber);

  G4HadFinalState* finalState = impl->cascade->ApplyYourself(projectile, target);
  if (finalState == nullptr) {
    detail::countRun(3);
    return false;
  }

  const std::size_t nSecondaries =
      static_cast<std::size_t>(finalState->GetNumberOfSecondaries());
  counters().secondaries += static_cast<unsigned long>(nSecondaries);
  if (nSecondaries == 0) {
    detail::countRun(3);
    return false;
  }

  // Total energy ledger, so a job states whether the conversion conserves energy
  // instead of an argument about what copyOutputToHadronicResult does. The target
  // nucleus mass belongs on the incoming side: the fragments and the residual
  // nucleus carry it out, and kinetic energy alone cannot balance a spallation,
  // where the mass defect comes out as kinetic energy. G4Nucleus has no mass
  // accessor in this release, so the mass comes from the table with the same
  // (A, Z) the nucleus was built from, in MeV.
  const double targetMass =
      G4NucleiProperties::GetNuclearMass(massNumber, atomicNumber);
  const double totalEnergyIn =
      std::sqrt(momentum * momentum + mass * mass) + targetMass;
  const double pInX = momentum * g4Direction.x();
  const double pInY = momentum * g4Direction.y();
  const double pInZ = momentum * g4Direction.z();
  double totalEnergyOut = 0.;
  double pOutX = 0.;
  double pOutY = 0.;
  double pOutZ = 0.;

  const bool dumpOn = detail::cascadeDump().enabled;
  std::vector<std::array<double, 5>> dumpKids;
  const Acts::Vector4 position = particle.fourPosition();
  for (std::size_t i = 0; i < nSecondaries; ++i) {
    const G4HadSecondary* secondary = finalState->GetSecondary(i);
    if (secondary == nullptr) {
      continue;
    }
    const G4DynamicParticle* childParticle = secondary->GetParticle();
    if (childParticle == nullptr) {
      continue;
    }
    const G4ParticleDefinition* childDefinition =
        childParticle->GetDefinition();
    if (childDefinition == nullptr) {
      continue;
    }

    Particle child(particle.particleId().makeDescendant(i),
                   static_cast<Acts::PdgParticle>(
                       childDefinition->GetPDGEncoding()));
    // The Bertini cascade works in the frame where the projectile is along +z
    // and returns the secondaries in that frame; rotate them to the lab
    // direction of the projectile. Without this the summed secondary momentum
    // is |p_in| along +z whatever the projectile direction, which is what the
    // dump of 226 cascades showed (cos(p_in, p_out) median 0.77).
    G4ThreeVector childDirection = childParticle->GetMomentumDirection();
    childDirection.rotateUz(g4Direction);
    const double childMomentum = childParticle->GetTotalMomentum();
    const double childMass = childDefinition->GetPDGMass();
    totalEnergyOut +=
        std::sqrt(childMomentum * childMomentum + childMass * childMass);
    pOutX += childMomentum * childDirection.x();
    pOutY += childMomentum * childDirection.y();
    pOutZ += childMomentum * childDirection.z();
    child.setPosition4(position);
    child.setDirection(childDirection.x(), childDirection.y(),
                       childDirection.z());
    child.setAbsoluteMomentum(childParticle->GetTotalMomentum() /
                              kActsToG4Momentum);
    child.setMass(childDefinition->GetPDGMass() / kActsToG4Momentum);
    child.setCharge(childDefinition->GetPDGCharge());
    child.setProcess(GenerationProcess::eNuclearInteraction);
    generated.push_back(child);
    if (dumpOn) {
      dumpKids.push_back(
          {static_cast<double>(childDefinition->GetPDGEncoding()),
           childMomentum * childDirection.x(), childMomentum * childDirection.y(),
           childMomentum * childDirection.z(),
           std::sqrt(childMomentum * childMomentum + childMass * childMass)});
    }
  }

  {
    Counters& c = counters();
    c.energyIn += totalEnergyIn;
    c.energyOut += totalEnergyOut;
    const double deviation =
        totalEnergyIn > 0. ? std::abs(totalEnergyOut - totalEnergyIn) / totalEnergyIn
                           : 0.;
    // Bounded diagnostic: the first few cascades that move kinetic energy by more
    // than half, printed with their final state, so one job names the particle
    // that carries the discrepancy instead of only reporting a ratio.
    if (deviation > 0.5 && c.diagnosed < 5) {
      ++c.diagnosed;
      G4cout << "[ActsFatrasG4] energy check pdg=" << particle.pdg()
             << " total in=" << totalEnergyIn << " out=" << totalEnergyOut
             << " children=" << nSecondaries << G4endl;
      for (std::size_t j = 0; j < nSecondaries; ++j) {
        const G4HadSecondary* sec = finalState->GetSecondary(j);
        if (sec == nullptr || sec->GetParticle() == nullptr) {
          continue;
        }
        const G4DynamicParticle* dp = sec->GetParticle();
        G4cout << "    child pdg=" << dp->GetPDGcode()
               << " p=" << dp->GetTotalMomentum()
               << " mass=" << dp->GetMass() << G4endl;
      }
    }
    if (deviation > c.worstDeviation) {
      c.worstDeviation = deviation;
    }
    if (deviation > 0.05) {
      ++c.energyViolations;
    }
    const double rx = pOutX - pInX;
    const double ry = pOutY - pInY;
    const double rz = pOutZ - pInZ;
    const double residual = std::sqrt(rx * rx + ry * ry + rz * rz);
    if (residual > c.momentumResidual) {
      c.momentumResidual = residual;
    }
  }

  // The cascade final state carries the whole interaction, so the incoming
  // hadron is absorbed. Zero momentum makes the output selector reject it and
  // the killed outcome ends the truth line of the primary.
  particle.setAbsoluteMomentum(0.);
  particle.killParticle(SimulationOutcome::KilledInteraction);

  if (dumpOn) {
    detail::dumpCascade(static_cast<int>(particle.pdg()), momentum, massNumber,
                        atomicNumber, totalEnergyIn, totalEnergyOut, pInX, pInY,
                        pInZ, pOutX, pOutY, pOutZ, dumpKids);
  }

  // Geant4 reuses a single final state per model and expects the caller to
  // reset it, otherwise the secondaries accumulate across interactions.
  finalState->Clear();

  detail::countRun(4);
  return true;
}

}  // namespace ActsFatras
