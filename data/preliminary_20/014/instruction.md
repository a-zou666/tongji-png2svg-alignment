# Drawing 014 (Structural)

Convert `input/drawing.png` (1200x900) into a flat canonical SVG containing only `<line>`, `<path>` (constant-radius arc), `<circle>`, and `<text>` elements.

- Root must declare `xmlns="http://www.w3.org/2000/svg"`, `width="1200"`, `height="900"`, `viewBox="0 0 1200 900"`.
- Allowed `data-semantic-name` labels: grid, elevator, stairs, drain, opening, wall, concrete_column, steel_column, concrete_beam, steel_beam, foundation, pile, rebar, fire_hydrant, annotation.
- Discipline notes: Structural framing plan with grid, columns, beams, foundations, piles, rebar.
