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
#include "G4Nucleus.hh"
#include "G4ParticleDefinition.hh"
#include "G4ParticleTable.hh"
#include "G4PhysListFactory.hh"
#include "G4RunManager.hh"
#include "G4RunManagerKernel.hh"
#include "G4TheoFSGenerator.hh"
#include "G4ThreeVector.hh"
#include "G4VModularPhysicsList.hh"

#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <execinfo.h>
#include <memory>
#include <mutex>
#include <set>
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

/// Dump a backtrace on a fatal signal. Installed only when ACTS_G4HAD_DEBUG is
/// set, because the transform log records the signal but never a stack.
void g4HadSignalHandler(int sig) {
  void* frames[64];
  const int n = ::backtrace(frames, 64);
  ::backtrace_symbols_fd(frames, n, 2);
  std::signal(sig, SIG_DFL);
  ::raise(sig);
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

/// Diagnostic counters, active only when ACTS_G4HAD_DEBUG is set.
struct Counters {
  long arm{0};
  long armReject{0};
  long outcome[6]{};

  void dump(const char* reason) {
    if (std::getenv("ACTS_G4HAD_DEBUG") == nullptr) {
      return;
    }
    std::fprintf(stderr,
                 "G4HAD %s arm=%ld armReject=%ld vacuum=%ld rejected=%ld "
                 "noG4Particle=%ld noSecondaries=%ld noIonProcessManager=%ld "
                 "interactions=%ld\n",
                 reason, arm, armReject, outcome[0], outcome[1], outcome[2],
                 outcome[3], outcome[5], outcome[4]);
  }
};

Counters& counters() {
  static Counters c;
  return c;
}

}  // namespace

namespace ActsFatras {

namespace detail {

void countArm(bool canInteract) {
  Counters& c = counters();
  if (canInteract) {
    ++c.arm;
  } else {
    ++c.armReject;
  }
  c.dump("arm");
}

void countRun(int outcome) {
  if (outcome < 0 || outcome >= 6) {
    return;
  }
  Counters& c = counters();
  ++c.outcome[outcome];
  c.dump("run");
}

}  // namespace detail

struct G4HadronicInteraction::Impl {
  std::unique_ptr<PDGtoG4Converter> converter;
  std::unique_ptr<G4CascadeInterface> cascade;
  /// Set during initialise(), where the particle table is known to be stable.
  /// Probing it per event raced with the cascade inserting ions.
  bool ionReady = false;
  bool initialised = false;

  void initialise() {
    if (initialised) {
      return;
    }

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

    converter = std::make_unique<PDGtoG4Converter>();
    // The string model is not built here. G4FTFModel needs the parton and
    // diquark definitions that only a physics list inserts, so the Bertini
    // cascade covers the whole range up to its energy ceiling.
    cascade = std::make_unique<G4CascadeInterface>();

    G4ParticleTable* table = G4ParticleTable::GetParticleTable();
    G4ParticleDefinition* ion =
        table != nullptr ? table->FindParticle("GenericIon") : nullptr;
    ionReady = ion != nullptr && ion->GetProcessManager() != nullptr;

    initialised = true;
  }
};

G4HadronicInteraction::G4HadronicInteraction()
    : G4HadronicInteraction(Config{}) {}

G4HadronicInteraction::G4HadronicInteraction(Config config)
    : m_cfg(config), m_impl(std::make_shared<Impl>()) {}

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

  const Acts::Material& material = slab.material();
  const int atomicNumber = static_cast<int>(std::lround(material.Z()));
  const int massNumber = static_cast<int>(std::lround(material.Ar()));
  if (atomicNumber < 1 || massNumber < 1) {
    detail::countRun(1);
    return false;
  }

  static std::once_flag handlerOnce;
  std::call_once(handlerOnce, []() {
    if (std::getenv("ACTS_G4HAD_DEBUG") != nullptr) {
      std::signal(SIGSEGV, g4HadSignalHandler);
      std::signal(SIGABRT, g4HadSignalHandler);
    }
  });
  // Serialise the whole Geant4 section across worker threads.
  const std::lock_guard<std::mutex> g4Lock(g4Mutex());

  // Each worker thread keeps its own model chain.
  thread_local std::shared_ptr<Impl> threadImpl;
  if (threadImpl == nullptr) {
    threadImpl = std::make_shared<Impl>();
  }
  Impl* impl = threadImpl.get();
  impl->initialise();

  G4ParticleDefinition* definition =
      impl->converter->getParticleDefinition(particle.pdg());
  if (definition == nullptr) {
    detail::countRun(2);
    return false;
  }

  // The Bertini evaporation stage creates ion definitions at run time and
  // dereferences the generic ion process manager. Readiness is established once
  // in initialise() and cached, because probing the particle table per event
  // raced with the cascade inserting ions.
  if (!impl->ionReady) {
    detail::countRun(5);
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
  if (nSecondaries == 0) {
    detail::countRun(3);
    return false;
  }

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
    const G4ThreeVector& childDirection = childParticle->GetMomentumDirection();
    child.setPosition4(position);
    child.setDirection(childDirection.x(), childDirection.y(),
                       childDirection.z());
    child.setAbsoluteMomentum(childParticle->GetTotalMomentum() /
                              kActsToG4Momentum);
    child.setMass(childDefinition->GetPDGMass() / kActsToG4Momentum);
    child.setCharge(childDefinition->GetPDGCharge());
    child.setProcess(GenerationProcess::eNuclearInteraction);
    generated.push_back(child);
  }

  // Geant4 reuses a single final state per model and expects the caller to
  // reset it, otherwise the secondaries accumulate across interactions.
  finalState->Clear();

  detail::countRun(4);
  return true;
}

}  // namespace ActsFatras
