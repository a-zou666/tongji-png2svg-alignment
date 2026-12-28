# Drawing 005 (Architectural)

Convert `input/drawing.png` (1200x900) into a flat canonical SVG containing only `<line>`, `<path>` (constant-radius arc), `<circle>`, and `<text>` elements.

- Root must declare `xmlns="http://www.w3.org/2000/svg"`, `width="1200"`, `height="900"`, `viewBox="0 0 1200 900"`.
- Allowed `data-semantic-name` labels: grid, single_leaf_door, double_leaf_door, unequal_leaf_double_door, other_door, elevator, stairs, sink, urinal, toilet, bathtub, squat_toilet, other_plumbing_fixture, drain, table, chair, bed, sofa, opening, glass, wall, concrete_column, steel_column, parking_space, fire_hydrant, annotation.
- Discipline notes: Architectural floor plan with grid, walls, columns, doors, windows, stairs, elevator.
