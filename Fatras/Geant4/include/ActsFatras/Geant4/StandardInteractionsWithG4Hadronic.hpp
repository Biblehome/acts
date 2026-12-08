// This file is part of the ACTS project.
//
// Copyright (C) 2016 CERN for the benefit of the ACTS project
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include "ActsFatras/Geant4/G4FastSimHadronicInteraction.hpp"
#include "ActsFatras/Kernel/InteractionList.hpp"
#include "ActsFatras/Kernel/PointLikeProcess.hpp"
#include "ActsFatras/Physics/StandardInteractions.hpp"

namespace ActsFatras {

/// Charged interactions with the Geant4 hadronic final state.
///
/// The electro-magnetic content is the standard charged list, unchanged, with a
/// point-like hadronic process appended. That process is the Geant4 fast
/// simulation model, so the final state is produced through a
/// G4VFastSimulationModel while the list type stays the one the simulator tool
/// already holds. The type differs from StandardChargedElectroMagneticInteractions,
/// so a simulator built on it cannot be exchanged with one built on the standard
/// list at run time.
using StandardChargedInteractionsWithG4Hadronic =
    InteractionList<detail::StandardScattering, detail::StandardBetheBloch,
                    detail::StandardBetheHeitler,
                    PointLikeProcess<G4FastSimHadronicInteraction,
                                     ChargedSelector, detail::SelectPMin,
                                     detail::SelectPMin>>;

/// Construct the charged interactions with the Geant4 hadronic model.
/// @param minimumAbsMomentum lower p cut on output particles
/// @return Configured interaction list
StandardChargedInteractionsWithG4Hadronic
makeStandardChargedInteractionsWithG4Hadronic(double minimumAbsMomentum);

}  // namespace ActsFatras
