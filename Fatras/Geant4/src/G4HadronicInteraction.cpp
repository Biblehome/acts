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

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <mutex>
#include <set>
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
