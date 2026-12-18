// This file is part of the ACTS project.
//
// Copyright (C) 2016 CERN for the benefit of the ACTS project
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include "Acts/Definitions/Units.hpp"
#include "Acts/Material/MaterialSlab.hpp"
#include "ActsFatras/EventData/Particle.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace ActsFatras {

namespace detail {
/// Bookkeeping for the hadronic model, always on, printed at process exit so a
/// job states what the model did.
/// @param canInteract Whether arming accepted the particle
void countArm(bool canInteract);
/// @param outcome 0 vacuum, 1 rejected, 2 no G4 particle, 3 no secondaries,
/// 4 interaction
void countRun(int outcome);
}  // namespace detail


/// Hadronic interaction model that delegates the final state to Geant4.
///
/// The path limit is sampled in units of the nuclear interaction length L0 with
/// a unit mean free path, and the final state comes from the Bertini cascade,
/// which covers the whole range up to its own energy ceiling. The target nucleus
/// is taken from the material slab at the interaction point, which is why the
/// model implements the slab-aware `run` overload.
///
/// The model refuses to act on a vacuum slab, where a target nucleus would make
/// the model fire in the beam pipe and in the tracking volume.
class G4HadronicInteraction {
 public:
  /// Model configuration.
  struct Config {
    /// Kinetic energy below which no interaction is generated, in native units.
    double energyThreshold = 100. * Acts::UnitConstants::MeV;
  };

  /// Construct with the default configuration.
  G4HadronicInteraction();

  /// Construct with an explicit configuration.
  /// @param config Model configuration
  explicit G4HadronicInteraction(Config config);

  ~G4HadronicInteraction();

  /// Copies share the Geant4 model chain, which is required because the
  /// simulation actor holding this model is copy-constructed per propagation.
  G4HadronicInteraction(const G4HadronicInteraction&) = default;
  G4HadronicInteraction& operator=(const G4HadronicInteraction&) = default;
  G4HadronicInteraction(G4HadronicInteraction&&) noexcept = default;
  G4HadronicInteraction& operator=(G4HadronicInteraction&&) noexcept = default;

  /// Generate the path limits for the point-like interaction.
  /// @tparam generator_t Random number generator type
  /// @param generator The random number generator
  /// @param particle The ingoing particle
  /// @return Infinite X0 limit and the accumulated L0 limit
  template <typename generator_t>
  std::pair<double, double> generatePathLimits(generator_t& generator,
                                               const Particle& particle) const {
    constexpr double inf = std::numeric_limits<double>::infinity();
    const bool can = canInteract(particle);
    detail::countArm(can);
    if (!can) {
      return {inf, inf};
    }
    std::uniform_real_distribution<double> uniform{0., 1.};
    const double sample = std::max(uniform(generator), 1e-12);
    return {inf, particle.pathInL0() - std::log(sample)};
  }

  /// Generate a hadronic interaction.
  /// @tparam generator_t Random number generator type
  /// @param generator The random number generator, unused, Geant4 samples
  /// @param slab Material slab at the interaction point
  /// @param particle The ingoing particle
  /// @param generated Additional generated particles
  /// @return True if an interaction was generated
  template <typename generator_t>
  bool run(generator_t& generator, const Acts::MaterialSlab& slab,
           Particle& particle, std::vector<Particle>& generated) const {
    (void)generator;
    return interact(slab, particle, generated);
  }

 private:
  /// Whether the model can act on this particle at all.
  /// @param particle The particle to check
  /// @return True if the particle is a hadron above the energy threshold
  bool canInteract(const Particle& particle) const;

  /// Generate the final state with Geant4.
  /// @param slab Material slab at the interaction point
  /// @param particle The ingoing particle
  /// @param generated Additional generated particles
  /// @return True if an interaction was generated
  bool interact(const Acts::MaterialSlab& slab, Particle& particle,
                std::vector<Particle>& generated) const;

  Config m_cfg;
};

}  // namespace ActsFatras
