// This file is part of the ACTS project.
//
// Copyright (C) 2016 CERN for the benefit of the ACTS project
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include "Acts/Material/MaterialSlab.hpp"
#include "ActsFatras/EventData/Particle.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <utility>
#include <vector>

namespace ActsFatras {

/// Nuclear interaction model that returns its final states through a Geant4
/// fast simulation model.
///
/// Geant4 describes a parameterised response as a `G4VFastSimulationModel`
/// attached to a `G4Region`, driven by `G4FastSimulationManager`. This class
/// builds one such region, model and manager per target nucleus, and per
/// interaction hands a `G4Track` to the manager, which triggers the model and
/// fills a `G4FastStep` with the secondaries. The final state is produced by the
/// Bertini cascade inside the model, so the physics is standard Geant4 hadronic
/// physics while the interface is the fast simulation one.
///
/// The target is part of the geometry by construction: one region per (Z, A)
/// pair, filled with a single element material, so the model reads the nucleus
/// from the volume it is registered on instead of from a side channel.
class G4FastSimHadronicInteraction {
 public:
  /// Configuration.
  struct Config {
    /// Kinetic energy below which the model declines the projectile, in GeV.
    /// Same default as the direct model: one hundred MeV.
    double energyThreshold = 0.1;
  };

  G4FastSimHadronicInteraction();
  explicit G4FastSimHadronicInteraction(Config config);
  ~G4FastSimHadronicInteraction();

  /// Copies share the Geant4 environment, which is required because the
  /// simulation actor holding this model is copy-constructed per propagation.
  G4FastSimHadronicInteraction(const G4FastSimHadronicInteraction&) = default;
  G4FastSimHadronicInteraction& operator=(const G4FastSimHadronicInteraction&) =
      default;
  G4FastSimHadronicInteraction(G4FastSimHadronicInteraction&&) noexcept =
      default;
  G4FastSimHadronicInteraction& operator=(G4FastSimHadronicInteraction&&) noexcept =
      default;

  /// Generate the path limits for the point-like interaction.
  ///
  /// The exponential is armed here and the final state is produced in run(), so
  /// the interaction point distribution is identical to the direct model.
  ///
  /// @tparam generator_t random number generator type
  /// @param generator the random number generator
  /// @param particle the ingoing particle
  /// @return infinite X0 limit and the sampled L0 limit
  template <typename generator_t>
  std::pair<double, double> generatePathLimits(generator_t& generator,
                                               const Particle& particle) const {
    constexpr double inf = std::numeric_limits<double>::infinity();
    if (!canInteract(particle)) {
      return {inf, inf};
    }
    std::uniform_real_distribution<double> uniform{0., 1.};
    const double sample = std::max(uniform(generator), 1e-12);
    return {inf, -std::log(sample)};
  }

  /// Interface of a point like process. The generator is not used here: the
  /// final state comes from Geant4, which draws from its own engine.
  ///
  /// @param generator random generator of the host simulation, unused
  /// @param slab material slab at the interaction point
  /// @param particle the incoming particle, left unchanged
  /// @param generated additional generated particles
  /// @return whether an interaction was generated
  template <typename generator_t>
  bool run(generator_t& generator, const Acts::MaterialSlab& slab,
           Particle& particle, std::vector<Particle>& generated) const {
    (void)generator;
    return interact(slab, particle, generated);
  }

 private:
  /// Whether the particle is a hadron above the configured threshold.
  bool canInteract(const Particle& particle) const;

  /// Run the fast simulation model on the particle in the given slab.
  bool interact(const Acts::MaterialSlab& slab, Particle& particle,
                std::vector<Particle>& generated) const;

  struct Impl;
  Config m_cfg;
  std::shared_ptr<Impl> m_impl;
};

}  // namespace ActsFatras
