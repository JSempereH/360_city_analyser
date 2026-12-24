# Demo review

The Madrid Salesas walk on the home page shows four buildings. It is an example of how the tool works with a vision model behind an API: the presentation replays saved answers, and it does not measure accuracy.

In December 2026 the four were checked again and corrected. The rule: an answer states only what the street photos support, and anything else stays open for an engineer.

## What changed

| Building | Before | Now | Why |
|---|---|---|---|
| Argensola 30 (`way/116872534`) | `MUR/LWAL/HEX:7` | `MUR/LWAL/HEX:6` | Five rows of balconies over the ground floor, not six. The room in the turret is not a storey of the building. |
| Monte Esquinza 30 (`way/117975340`) | `CR/LFINF/HEX:8` | `CR/L99/HEX:7` | Wide balconies on thin slabs suggest concrete, but brick covers the structure and the period mixed both systems. Seven rows of windows over a half-buried basement. |
| Monte Esquinza 41 (`way/117975323`) | `CR/LFINF/HEX:8` | `CR/L99/HEX:7` | The concrete is in plain sight, but the facade is concrete walls and fins. No masonry infill is visible, so "infilled frame" had no support. |
| Almagro 9 (`way/350528284`) | `S/LFM/HEX:7` | `MAT99/L99/HEX:8` | Steel was a guess from the glass and metal skin. The base is two storeys tall. |

`L99` and `MAT99` are the GEM codes for an unknown lateral system and material.

## Checked against other sources

These sources were used to check the answers, not to fill them in. None of them states the lateral system of any of the four buildings, so those that are open stay open.

- **Almagro 9** is not a new building. It was [designed in 1977 and built in 1978-1984](https://fcoam.eu/guia/F2/F2.565.htm); the refurbishment of 2009-2011 replaced its facades. The [architects' project sheet](https://pro-tectonica-s3.s3.eu-west-1.amazonaws.com/gca_1553244346.pdf) gives eight storeys and does not name the material of the frame. The earlier answer dated it 2018.
- **Monte Esquinza 41** (Javier Carvajal, 1966-1968): the [guide of the Madrid architects' association](https://fcoam.eu/guia/F2/F2.465.htm) says concrete forms both the structure and the enclosure.
- **Monte Esquinza 30**: the same guide lists [housing at Monte Esquinza 28 and 30](https://fcoam.eu/guia/L2/L2.519.htm), a project of 1944. The cadastre says 1970. The earlier answer called it a building of the interwar years.
- **Argensola 30**: the cadastre dates it 1910, which fits load-bearing masonry. No source for its structure was found.

The Spanish cadastre records more storeys than can be counted from the street:

| Building | Counted | Cadastre |
|---|---:|---:|
| Argensola 30 | 6 | 7 |
| Monte Esquinza 30 | 7 | 8 |
| Monte Esquinza 41 | 7 | 9 |
| Almagro 9 | 8 | 9 |

It keeps the highest part of each building, so a turret, a set-back attic or a rooftop room may explain the difference. That was not confirmed.

## Not reviewed

- The other buildings of `demo/madrid-salesas-demo.curation.json`, and the Valencia and Madrid centro demos, have not had this second check. Their answers may contain the same kinds of error.
- No structural engineer has reviewed any of these answers.
