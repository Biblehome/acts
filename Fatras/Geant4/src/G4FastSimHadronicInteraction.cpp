// This file is part of the ACTS project.
//
// Copyright (C) 2016 CERN for the benefit of the ACTS project
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "ActsFatras/Geant4/G4FastSimHadronicInteraction.hpp"

#include "Acts/Definitions/Algebra.hpp"
#include "Acts/Definitions/PdgParticle.hpp"
#include "Acts/Material/Material.hpp"
#include "ActsFatras/EventData/GenerationProcess.hpp"
#include "ActsFatras/Geant4/DummyDetectorConstruction.hpp"
#include "ActsFatras/Geant4/PDGtoG4Converter.hpp"

#include "G4Box.hh"
#include "G4CascadeInterface.hh"
#include "G4DynamicParticle.hh"
#include "G4Element.hh"
#include "G4FastSimulationManager.hh"
#include "G4FastStep.hh"
#include "G4FastTrack.hh"
#include "G4HadFinalState.hh"
#include "G4HadProjectile.hh"
#include "G4HadSecondary.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4Nucleus.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleDefinition.hh"
#include "G4ParticleTable.hh"
#include "G4PhysListFactory.hh"
#include "G4Region.hh"
#include "G4RunManager.hh"
#include "G4RunManagerKernel.hh"
#include "G4SystemOfUnits.hh"
#include "G4ThreeVector.hh"
#include "G4Track.hh"
#include "G4VFastSimulationModel.hh"
#include "G4VModularPhysicsList.hh"
#include "G4Navigator.hh"

#include <cmath>
#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <vector>

namespace {

/// Acts momenta are in GeV, Geant4 momenta in MeV.
constexpr double kActsToG4Momentum = 1000.;

/// Energy ceiling of the cascade, in MeV.
constexpr double kMaxCascadeEnergy = 20. * 1000.;

/// Geant4 hadronic models mutate global tables and are not thread safe.
std::mutex& g4Mutex() {
  static std::mutex m;
  return m;
}

/// Absolute PDG ids of the hadrons this model describes.
const std::set<int>& hadronPdgIds() {
  static const std::set<int> ids = {
      111,   211,   321,   310,   130,   2212,  2112,  311,   3222,
      3212,  3112,  3122,  3312,  3322,  3334,  411,   421,   431,
      4122,  4212,  4232,  4132,  4222,  4322,  4332,  221,   331,
      223,   213,   313,   323,   10213, 10223, 10313, 10323,
  };
  return ids;
}

bool isHadron(int absPdg) {
  if (absPdg <= 0) {
    return false;
  }
  if (hadronPdgIds().count(absPdg) != 0) {
    return true;
  }
  return absPdg >= 1000000000;
}

}  // namespace

namespace ActsFatras {

/// The fast simulation model itself.
///
/// Geant4 requires exactly three things from a model: it says which particles it
/// covers, it decides whether to take over the current step, and it returns the
/// final state as a `G4FastStep`. The final state here is produced by the
/// Bertini cascade, which is the same physics the direct model calls, so the
/// two paths differ in the interface they honour and not in what they compute.
class FatrasHadronicFastModel : public G4VFastSimulationModel {
 public:
  FatrasHadronicFastModel(const G4String& name, int atomicNumber, int massNumber)
      : G4VFastSimulationModel(name),
        m_atomicNumber(atomicNumber),
        m_massNumber(massNumber),
        m_cascade(std::make_unique<G4CascadeInterface>()) {}

  ~FatrasHadronicFastModel() override = default;

  FatrasHadronicFastModel(const FatrasHadronicFastModel&) = delete;
  FatrasHadronicFastModel& operator=(const FatrasHadronicFastModel&) = delete;

  G4bool IsApplicable(const G4ParticleDefinition& particle) override {
    return isHadron(std::abs(particle.GetPDGEncoding()));
  }

  G4bool ModelTrigger(const G4FastTrack& fastTrack) override {
    const G4Track* track = fastTrack.GetPrimaryTrack();
    if (track == nullptr) {
      return false;
    }
    const G4double kinetic = track->GetKineticEnergy();
    return kinetic > 0. && kinetic <= kMaxCascadeEnergy;
  }

  void DoIt(const G4FastTrack& fastTrack, G4FastStep& fastStep) override {
    const G4Track* track = fastTrack.GetPrimaryTrack();
    if (track == nullptr || track->GetDynamicParticle() == nullptr) {
      return;
    }
    const G4DynamicParticle* primary = track->GetDynamicParticle();
    const G4ParticleDefinition* definition = primary->GetDefinition();
    if (definition == nullptr) {
      return;
    }

    G4DynamicParticle projectileParticle(definition,
                                        primary->GetMomentumDirection(),
                                        primary->GetKineticEnergy());
    G4HadProjectile projectile(projectileParticle);
    G4Nucleus target(m_massNumber, m_atomicNumber);

    G4HadFinalState* finalState = m_cascade->ApplyYourself(projectile, target);
    if (finalState == nullptr) {
      return;
    }

    const std::size_t nSecondaries =
        static_cast<std::size_t>(finalState->GetNumberOfSecondaries());
    fastStep.SetNumberOfSecondaryTracks(static_cast<G4int>(nSecondaries));
    const G4ThreeVector origin = track->GetPosition();
    const G4double time = track->GetGlobalTime();
    for (std::size_t i = 0; i < nSecondaries; ++i) {
      const G4HadSecondary* secondary = finalState->GetSecondary(i);
      if (secondary == nullptr || secondary->GetParticle() == nullptr) {
        continue;
      }
      // Global coordinates: this model is not placed in the tracking geometry,
      // so there is no envelope frame to convert from.
      fastStep.CreateSecondaryTrack(*secondary->GetParticle(), origin, time,
                                    false);
    }
    // Geant4 reuses one final state per model and expects the caller to reset it.
    finalState->Clear();
  }

 private:
  int m_atomicNumber;
  int m_massNumber;
  std::unique_ptr<G4CascadeInterface> m_cascade;
};

namespace {

/// One Geant4 environment per target nucleus: a region holding a single element
/// material, its own navigator so the fast track resolves its frame without a
/// tracking geometry, the model, and the manager that drives it.
struct Target {
  G4Element* element = nullptr;
  G4Material* material = nullptr;
  G4Box* box = nullptr;
  G4LogicalVolume* logical = nullptr;
  G4VPhysicalVolume* physical = nullptr;
  G4Region* region = nullptr;
  G4Navigator* navigator = nullptr;
  G4FastSimulationManager* manager = nullptr;
  FatrasHadronicFastModel* model = nullptr;
};

}  // namespace

struct G4FastSimHadronicInteraction::Impl {
  std::unique_ptr<PDGtoG4Converter> converter;
  std::map<int, Target> targets;
  bool ionReady = false;
  bool initialised = false;

  static int key(int atomicNumber, int massNumber) {
    return atomicNumber * 10000 + massNumber;
  }

  void initialise() {
    if (initialised) {
      return;
    }

    // Geant4 refuses particle table access before a physics list exists. The
    // host may already own the kernel, and a second one raises G4Exception
    // Run0002, so require both to be absent and build once.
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

    G4ParticleTable* table = G4ParticleTable::GetParticleTable();
    if (table != nullptr) {
      const char* kinds[] = {"proton",  "neutron", "pi+",   "pi-",
                             "pi0",     "K+",      "K-",    "GenericIon"};
      for (const char* kind : kinds) {
        G4ParticleDefinition* def = table->FindParticle(kind);
        if (def == nullptr || def->GetProcessManager() != nullptr) {
          continue;
        }
        G4DynamicParticle warmUp(def, G4ThreeVector(0., 0., 1.), 100.);
        G4HadProjectile warmProjectile(warmUp);
        G4Nucleus warmTarget(12, 6);
        G4CascadeInterface warmCascade;
        warmCascade.ApplyYourself(warmProjectile, warmTarget);
      }
    }
    G4ParticleDefinition* ion =
        table != nullptr ? table->FindParticle("GenericIon") : nullptr;
    ionReady = ion != nullptr && ion->GetProcessManager() != nullptr;

    initialised = true;
  }

  /// Build the region, model and manager for one target nucleus.
  Target* target(int atomicNumber, int massNumber) {
    const int k = key(atomicNumber, massNumber);
    auto it = targets.find(k);
    if (it != targets.end()) {
      return &it->second;
    }

    Target t;
    const G4String suffix = G4String(std::to_string(atomicNumber)) + "_" +
                            std::to_string(massNumber);
    t.element = new G4Element("FatrasFastElement_" + suffix, "Ff" + suffix,
                              static_cast<G4double>(atomicNumber),
                              static_cast<G4double>(massNumber) * g / mole);
    t.material = new G4Material("FatrasFastMaterial_" + suffix,
                                2.33 * g / cm3, 1, kStateSolid);
    t.material->AddElement(t.element, 1);

    t.box = new G4Box("FatrasFastBox_" + suffix, 1. * m, 1. * m, 1. * m);
    t.logical = new G4LogicalVolume(t.box, t.material,
                                    "FatrasFastLogical_" + suffix);
    t.physical = new G4PVPlacement(nullptr, G4ThreeVector(0., 0., 0.),
                                   "FatrasFastPhysical_" + suffix, t.logical,
                                   nullptr, false, 0);

    t.region = new G4Region("FatrasFastRegion_" + suffix);
    t.region->AddRootLogicalVolume(t.logical);

    t.navigator = new G4Navigator();
    t.navigator->SetWorldVolume(t.physical);

    t.model = new FatrasHadronicFastModel("FatrasHadronicFast_" + suffix,
                                          atomicNumber, massNumber);
    t.manager = new G4FastSimulationManager(t.region, true);
    t.manager->AddFastSimulationModel(t.model);

    auto res = targets.emplace(k, t);
    return &res.first->second;
  }
};

G4FastSimHadronicInteraction::G4FastSimHadronicInteraction()
    : G4FastSimHadronicInteraction(Config{}) {}

G4FastSimHadronicInteraction::G4FastSimHadronicInteraction(Config config)
    : m_cfg(config), m_impl(std::make_shared<Impl>()) {}

G4FastSimHadronicInteraction::~G4FastSimHadronicInteraction() = default;

bool G4FastSimHadronicInteraction::canInteract(const Particle& particle) const {
  const int absPdg = std::abs(static_cast<int>(particle.pdg()));
  if (!isHadron(absPdg)) {
    return false;
  }
  const double momentum = particle.absoluteMomentum();
  const double mass = particle.mass();
  const double kinetic = std::sqrt(momentum * momentum + mass * mass) - mass;
  return kinetic > m_cfg.energyThreshold;
}

bool G4FastSimHadronicInteraction::interact(
    const Acts::MaterialSlab& slab, Particle& particle,
    std::vector<Particle>& generated) const {
  if (slab.isVacuum()) {
    return false;
  }
  if (!canInteract(particle)) {
    return false;
  }

  const Acts::Material& material = slab.material();
  const int atomicNumber = static_cast<int>(std::lround(material.Z()));
  const int massNumber = static_cast<int>(std::lround(material.Ar()));
  if (atomicNumber < 1 || massNumber < 1) {
    return false;
  }

  const std::lock_guard<std::mutex> g4Lock(g4Mutex());

  // Each worker thread keeps its own kernel state and model chain.
  thread_local std::shared_ptr<Impl> threadImpl;
  if (threadImpl == nullptr) {
    threadImpl = std::make_shared<Impl>();
  }
  Impl* impl = threadImpl.get();
  impl->initialise();

  G4ParticleDefinition* definition =
      impl->converter->getParticleDefinition(particle.pdg());
  if (definition == nullptr || !impl->ionReady) {
    return false;
  }

  const G4double momentum = particle.absoluteMomentum() * kActsToG4Momentum;
  const G4double mass = definition->GetPDGMass();
  const G4double kinetic = std::sqrt(momentum * momentum + mass * mass) - mass;
  if (kinetic <= 0. || kinetic > kMaxCascadeEnergy) {
    return false;
  }

  const Acts::Vector3& direction = particle.direction();
  G4ThreeVector g4Direction(direction.x(), direction.y(), direction.z());
  if (g4Direction.mag2() <= 0.) {
    return false;
  }
  g4Direction = g4Direction.unit();

  Target* target = impl->target(atomicNumber, massNumber);

  const Acts::Vector4 position = particle.fourPosition();
  G4ThreeVector g4Position(position.x(), position.y(), position.z());
  G4DynamicParticle dynamic(definition, g4Direction, kinetic);
  G4Track track(&dynamic, 0., g4Position);
  track.SetTrackID(0);

  // Fatras decides when the interaction happens, so the model is triggered here
  // instead of by G4FastSimulationManagerProcess inside G4 stepping. The manager
  // stays constructed on the region and the model is asked through the same two
  // calls the manager itself makes, ModelTrigger and then DoIt. What is skipped
  // is G4FastStep::Initialize, which reads the G4Step of a tracked particle; an
  // interaction point chosen by Fatras has no G4Step behind it.
  G4FastTrack fastTrack(target->region, true);
  fastTrack.SetCurrentTrack(track, target->navigator);
  if (!target->model->ModelTrigger(fastTrack)) {
    return false;
  }
  G4FastStep fastStep;
  target->model->DoIt(fastTrack, fastStep);

  const G4int nSecondaries = fastStep.GetNumberOfSecondaries();
  if (nSecondaries <= 0) {
    return false;
  }

  for (G4int i = 0; i < nSecondaries; ++i) {
    const G4Track* childTrack = fastStep.GetSecondaryTrack(i);
    if (childTrack == nullptr || childTrack->GetDefinition() == nullptr) {
      continue;
    }
    const G4ParticleDefinition* childDefinition = childTrack->GetDefinition();
    const G4double childMass = childDefinition->GetPDGMass();
    const G4double childKinetic = childTrack->GetKineticEnergy();
    const G4double childMomentum =
        std::sqrt(childKinetic * childKinetic + 2. * childKinetic * childMass);
    const G4ThreeVector& childDirection = childTrack->GetMomentumDirection();

    Particle child(particle.particleId().makeDescendant(
                       static_cast<std::size_t>(i)),
                   static_cast<Acts::PdgParticle>(
                       childDefinition->GetPDGEncoding()));
    child.setPosition4(position);
    child.setDirection(childDirection.x(), childDirection.y(),
                       childDirection.z());
    child.setAbsoluteMomentum(childMomentum / kActsToG4Momentum);
    child.setMass(childMass / kActsToG4Momentum);
    child.setCharge(childDefinition->GetPDGCharge());
    child.setProcess(GenerationProcess::eNuclearInteraction);
    generated.push_back(child);
  }

  // The fast step owns the secondary tracks it created; without this the
  // destructor warns that the list is not empty and the tracks leak per event.
  fastStep.Clear();

  return true;
}

}  // namespace ActsFatras
