# CrownContact

[中文使用说明](README.zh-CN.md)

Map occlusal contact and geometric penetration on registered dental meshes. Compare maximum intercuspation (MIP) and a lateral position (LOP) using either projected gaps or nearest triangles. Runs locally on CPU. No patient data, trained models, registration, loss functions or crown optimization are included.

![Two synthetic curved sheets in two positions](examples/preview.png)

*Generated from mathematical surfaces. The illustration is not a patient scan.*

## Quick start

From the repository root, use a fresh Python 3.12 environment. Activate it before installing.

~~~sh
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# On Linux or macOS use: source .venv/bin/activate
python -m pip install .
python -m unittest discover -s tests -v
python examples/demo.py
~~~

The demo creates three synthetic OBJ meshes, runs both methods and writes CSVs and PNGs under demo-output/grid and demo-output/surface. Use a new output directory for each run. First execution compiles geometry kernels with Numba.

## Registered meshes

Supply a segmented upper crown and two lower antagonist poses in **millimetres**, in the same coordinates, with +Z pointing up and outward triangle winding. STL, OBJ and VTP are supported. Verify scale, axes and alignment before use. Do not supply a whole upper arch. No automatic alignment or motion reconstruction occurs.

~~~sh
python -m crowncontact --upper crown.stl --mip lower.obj --lop lateral.stl --out run-grid --smooth
python -m crowncontact --upper crown.stl --mip lower.obj --lop lateral.stl --method surface --out run-surface
python -m crowncontact --reference natural.stl --upper baseline.stl --comparison alternative.stl --mip lower.obj --lop lateral.stl --out run-three
~~~

Reference and comparison are optional existing meshes. Panels follow the order Reference, Upper, Comparison. Use the baseline for Upper to keep the grid fixed. Run `python -m crowncontact --help` for options.

## Choosing a method

**Grid** (default). At each XY site, interpolate the lowest upper and highest lower triangle heights. Gap = upper Z − lower Z. Contact includes gaps ≤ 0.20 mm. Penetration requires gap < 0. Each site contributes step² in projected area. Defaults are 160 samples per axis and 0.12 mm spacing. The first site is the mean upper vertex XY minus half the grid width on each axis. The evaluation footprint is the union of Upper and Reference projections intersected with each lower pose. Only sites covered by the measured crown are exported. Comparison-only extensions outside the footprint are excluded. Use --size and --step to check coverage and resolution. Vertical envelopes cannot resolve multiple layers or undercuts.

**Surface**. Sample lower vertices on faces with unit normal Z > 0.25. Split each retained triangle area equally across its three vertices and normalize the area-weighted incident normals. Search for the closest upper triangle using bounding boxes. Opposing normals require a dot product < −0.5. Contact requires opposing normals and distance < 0.20 mm, or a positive penetration flag. Penetration requires opposing normals, negative signed offset from the nearest face plane, upper normal Z < −0.25, distance > 0.01 mm, XY within the upper bounds expanded by 0.3 mm and a downward-facing upper triangle below the sample on the same vertical line. This is a geometric heuristic sensitive to winding, open edges and sampling. Area is on the retained lower surface. This method does not use the grid or its footprint.

--tau changes the contact threshold in mm. The strict versus inclusive inequalities match the respective original algorithms. Thresholds are research settings, not clinical recommendations. Do not pool areas or point counts across methods.

## Reading the output

- summary.csv gives sample counts, inclusive contact and penetration counts and areas (mm²), estimated penetration volume (mm³), area-weighted mean and maximum penetration depths (mm). Estimated volume is the sum of depth times sample area, not a Boolean mesh intersection. Empty penetration sets have zero depths.
- Per-model, per-pose CSVs contain XYZ, signed_distance_mm, weight_mm2, contact and penetration flags. Grid XYZ lies on the upper crown. Surface XYZ lies on the lower mesh and distance is negated only for confirmed penetration. Filter contact=1 or penetration=1 to extract points.
- upper.png shows the upper view from below. Blue/red show MIP contact/penetration and teal/orange show LOP contact/penetration. Penetration replaces contact color within a pose. Stripes show both poses. --smooth changes display masks only. Tiny features may be obscured. Use CSVs for measurement.
- Surface mode produces separate lower vertex projections side by side per crown. Marker size is illustrative.

Research software only. Geometric overlap is not a measurement of occlusal force. Check input quality and sensitivity to pose before interpreting results. Keep real meshes, outputs and identifying information outside the repository. Report issues with synthetic examples only.

## Source guide

- crowncontact/grid.py — triangle height interpolation
- crowncontact/surface.py — vertex sampling, nearest triangles, normals and ray checks
- crowncontact/analysis.py — mesh input, point flags and summaries
- crowncontact/plot.py — visualizations
- crowncontact/__main__.py — command-line workflow
- examples/demo.py and tests/test_geometry.py — synthetic example and regression tests

## Ten measurements against a reference

Install the updated dependencies with `python -m pip install .` from the project root. Use **grid** mode with a reference crown. For example, run the following on already aligned meshes.

~~~sh
python -m crowncontact --method grid --reference natural.stl --upper baseline.stl --comparison alternative.stl --mip lower.obj --lop lateral.stl --out measurements
~~~

The optional comparison is a second existing crown. Read **metrics.csv** for one row per candidate and pose. The synthetic demo compares identical surfaces as a sanity check. Surface mode still reports its original measurements separately. No patient observations, combined score, learned parameters or shape search are supplied.

For each pose, use the same grid for both crowns. Let G and E be the reference and candidate contact sets (including penetration). A and B are their projected areas, I is the area of their intersection. Multiply each count by the squared grid spacing s². Missing upper coverage is noncontact. The common evaluation domain is defined above, independently of the alternative. The four penetration measures describe the candidate itself.

| CSV field | Calculation | Interpretation |
|---|---|---|
| Ea | abs(A − B) / max(A, B) | Relative area discrepancy |
| Ed | W₁ / D | Normalized 3D transport distance |
| Eo | 1 − 2I / (A + B) | Overlap error |
| recall | I / A | Fraction of reference contact recovered |
| precision | I / B | Fraction of candidate contact on the reference |
| dice | 2I / (A + B) | Symmetric overlap |
| mean_depth_mm | Sum of depths divided by number of penetrating sites | Mean positive depth in mm |
| max_depth_mm | Largest positive depth | Maximum depth in mm |
| penetration_mm2 | Number of penetrating sites times s² | Projected area in mm² |
| estimated_mm3 | Sum of depths times s² | Estimated volume in mm³ |

For Ed, take the **lower** XYZ at each contact site in each set. Assign each set unit total mass, split equally across its sites. W₁ is the minimum total transport cost among all nonnegative flows with these two mass distributions as row and column sums. Cost per unit mass is Euclidean distance in XYZ. D is the diagonal length of the axis-aligned bounding box of **all lower samples in the evaluation domain**, including noncontacts. This uses exact discrete transport (POT), without slice projections. The dense solver stops above 25 million pair costs to limit memory use. A coarser grid changes the sampling and should be disclosed.

For negative vertical gaps, depth is the absolute gap. With no penetration all four penetration measures are zero. With no reference contact, leave Ea, Ed, Eo, recall and Dice blank. Precision then equals zero only when B is positive, otherwise it is blank. When A is positive but B is zero, the three errors are set to one and the three overlap scores to zero by convention. With both sets nonempty and D zero, Ed is blank. Blank fields are undefined, not zero. Lower errors and higher overlap scores indicate closer agreement. Dice and Eo convey the same overlap information.
