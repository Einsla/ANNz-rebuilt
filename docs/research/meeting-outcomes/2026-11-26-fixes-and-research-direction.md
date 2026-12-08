# ANNzPlus Python Rebuild — Meeting Outcome

**Date:** Thursday, 26 November 2026  
**Task focus:** Bug fixes and features for the Python app; clarification of the research direction.  
**Status:** Noted; items to be scheduled.

## Bugs to fix and features to add

- **File upload size:** Extend the catalogue upload limit beyond the current 200 MB.
- **Simpler interface:** Simplify the interface and remove unnecessary buttons.
- **Optimisation:** Use Adam only for optimisation.
- **Test data:** Add a function for testing data.

## Ideas worth exploring

- **Reverse neural network:** Investigate training the network in the reverse direction.
- **Forward/reverse consistency:** If the forward model matches, what does inference look like when the network is retrained in the reverse direction?

## Research direction

1. **Grouping:** Group galaxies by spectral range into 4 samples.
2. **Bands:** Each sample has 5 bands; the work will use 3 of them.
3. **Validation with log R:** For each band, first test the accuracy of the neural-network model by fitting log R.
4. **Reverse direction:** If the log R fit is accurate, work in the reverse direction to obtain log sigma (velocity dispersion).
5. **How log R is checked:** Compare the neural-network prediction of log R with log R obtained by calculation. The calculation may be the fundamental plane equation, or possibly something more complex. To be confirmed.

## Follow-up details

Priorities, owners, the exact log R calculation, and due dates are to be confirmed.
