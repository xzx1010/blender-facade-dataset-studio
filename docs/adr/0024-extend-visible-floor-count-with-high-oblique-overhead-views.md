# Extend visible-floor-count sampling with configurable high-oblique overhead views

Status: accepted

## Context

ADR-0012 defines the first-release facade View Family as frontal,
light/medium-oblique, and strong-oblique views. It explicitly excludes overhead
and nadir regimes until a later dataset decision. A visible-floor-count
consumer needs to configure an independent view distribution that can include
fewer elevated views than facade views. The complete-view-family rule cannot
express that requirement without changing the requested count or
over-representing overhead imagery.

Pure nadir imagery is not suitable for visible-floor-count supervision because
the roof can replace the facade as the dominant evidence. The requested fourth
regime therefore needs a separate, bounded definition and visibility gate.

## Decision

Visible-floor-count task datasets may use the versioned
`independent_samples` view-sampling mode with these four legal view bands:

- `frontal`;
- `light_medium_oblique`;
- `strong_oblique`;
- `high_oblique_overhead`.

`high_oblique_overhead` means an elevated, downward-looking oblique view that
retains the target facade and its projected floors. It is not a nadir or
roof-only aerial view. Every sample still computes its visible-floor-count
label from per-floor raster visibility truth using the confirmed threshold.

In `independent_samples` mode, every rendered view owns a unique Building
Recipe and recipe seed. Train, validation, and test allocation occurs before
rendering, so no related facade crosses splits. The confirmed view distribution
is supplied by the user, must contain the four legal bands, and must sum to one.
It may be non-uniform and may assign zero probability to a legal band when the
task owner intentionally excludes that regime. The output target is also
supplied by the user and is not fixed by this ADR.

The original `complete_recipe_family` mode remains unchanged for all existing
task datasets and continues to require the complete three-view facade family
per Building Recipe.

## Consequences

- A visible-floor-count package can use any confirmed output target and view
  distribution without weakening the existing three-view publication contract.
- Elevated samples are publishable only when at least one floor is visible and
  all package-level visibility, render-backend, split, provenance, and manual
  publication gates pass.
- Nadir, roof-only, drone-map, and unbounded overhead regimes remain outside the
  accepted task contract.
- Models trained with this curriculum should be evaluated by view band because
  the high-oblique subset is intentionally smaller and geometrically harder.
