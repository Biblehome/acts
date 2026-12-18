// This file is part of the ACTS project.
//
// Copyright (C) 2016 CERN for the benefit of the ACTS project
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "ActsFatras/Geant4/StandardInteractionsWithG4Hadronic.hpp"

namespace ActsFatras {

StandardChargedInteractionsWithG4Hadronic
makeStandardChargedInteractionsWithG4Hadronic(double minimumAbsMomentum) {
  StandardChargedInteractionsWithG4Hadronic pl;
  pl.get<detail::StandardBetheBloch>().selectOutputParticle.valMin =
      minimumAbsMomentum;
  pl.get<detail::StandardBetheHeitler>().selectOutputParticle.valMin =
      minimumAbsMomentum;
  pl.get<detail::StandardBetheHeitler>().selectChildParticle.valMin =
      minimumAbsMomentum;
  using G4Process =
      PointLikeProcess<G4HadronicInteraction, ChargedSelector,
                       detail::SelectPMin, detail::SelectPMin>;
  pl.get<G4Process>().selectOutputParticle.valMin = minimumAbsMomentum;
  pl.get<G4Process>().selectChildParticle.valMin = minimumAbsMomentum;
  return pl;
}

}  // namespace ActsFatras
