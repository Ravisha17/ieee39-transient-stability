/*
 * IEEE 39-bus (New England) one-line diagram coordinates.
 *
 * Single source of truth for the drawing: the page reads window.IEEE39_LAYOUT and the
 * FastAPI backend parses the JSON block between the two markers below for /api/topology.
 * Keep the block strict JSON (double quotes, no comments, no trailing commas).
 *
 *   buses.<n>   x, y   : centre of the bus bar (SVG user units, viewBox below)
 *               lbl    : [dx, dy, anchor] position of the bus-number label
 *               load   : [dx, dir] load arrow offset along the bar and direction ("down"/"up")
 *   gens.<n>    dir    : side of the bus the generator circle sits on (up/down/left/right)
 *   routes      "a-b"  : optional intermediate [x, y] waypoints for a branch
 *
 * The electrical data (branches, reactances, loads, generator MW) is NOT here: it comes from
 * ml_tsi/tsi_ml/topology.py through /api/topology.
 */
window.IEEE39_LAYOUT =
/*LAYOUT-JSON-START*/
{
  "viewBox": [0, 0, 1180, 860],
  "busWidth": 46,
  "genOffset": 50,
  "callout": [880, 762],
  "buses": {
    "1":  {"x": 100,  "y": 440, "lbl": [30, 5, "start"]},
    "2":  {"x": 100,  "y": 190, "lbl": [-30, 5, "end"]},
    "3":  {"x": 210,  "y": 350, "lbl": [-30, 5, "end"],   "load": [-14, "down"]},
    "4":  {"x": 210,  "y": 460, "lbl": [-30, 5, "end"],   "load": [-14, "down"]},
    "5":  {"x": 210,  "y": 570, "lbl": [-30, 5, "end"]},
    "6":  {"x": 340,  "y": 570, "lbl": [0, -11, "middle"]},
    "7":  {"x": 300,  "y": 670, "lbl": [-14, -11, "end"], "load": [0, "down"]},
    "8":  {"x": 210,  "y": 670, "lbl": [-30, 5, "end"],   "load": [14, "down"]},
    "9":  {"x": 100,  "y": 750, "lbl": [-30, 5, "end"]},
    "10": {"x": 570,  "y": 680, "lbl": [30, 5, "start"]},
    "11": {"x": 450,  "y": 660, "lbl": [0, 22, "middle"]},
    "12": {"x": 450,  "y": 560, "lbl": [-30, 5, "end"],   "load": [-14, "down"]},
    "13": {"x": 530,  "y": 570, "lbl": [30, 5, "start"]},
    "14": {"x": 390,  "y": 460, "lbl": [0, -11, "middle"]},
    "15": {"x": 510,  "y": 460, "lbl": [0, -11, "middle"], "load": [0, "down"]},
    "16": {"x": 640,  "y": 460, "lbl": [-26, -10, "end"], "load": [-12, "down"]},
    "17": {"x": 570,  "y": 350, "lbl": [30, 5, "start"]},
    "18": {"x": 390,  "y": 350, "lbl": [0, -11, "middle"], "load": [0, "down"]},
    "19": {"x": 700,  "y": 590, "lbl": [-30, 5, "end"]},
    "20": {"x": 700,  "y": 690, "lbl": [-30, 5, "end"],   "load": [14, "down"]},
    "21": {"x": 800,  "y": 400, "lbl": [0, -11, "middle"], "load": [0, "down"]},
    "22": {"x": 960,  "y": 400, "lbl": [0, -11, "middle"]},
    "23": {"x": 960,  "y": 520, "lbl": [-26, -10, "end"], "load": [0, "down"]},
    "24": {"x": 800,  "y": 520, "lbl": [26, -10, "start"], "load": [0, "down"]},
    "25": {"x": 330,  "y": 190, "lbl": [0, 22, "middle"]},
    "26": {"x": 570,  "y": 190, "lbl": [-26, -10, "end"]},
    "27": {"x": 570,  "y": 270, "lbl": [30, 5, "start"]},
    "28": {"x": 810,  "y": 260, "lbl": [0, 22, "middle"]},
    "29": {"x": 1040, "y": 190, "lbl": [30, 5, "start"]},
    "30": {"x": 100,  "y": 100, "lbl": [-30, 5, "end"]},
    "31": {"x": 380,  "y": 760, "lbl": [-30, 5, "end"]},
    "32": {"x": 570,  "y": 770, "lbl": [-30, 5, "end"]},
    "33": {"x": 830,  "y": 650, "lbl": [30, 5, "start"]},
    "34": {"x": 700,  "y": 770, "lbl": [-30, 5, "end"]},
    "35": {"x": 1090, "y": 400, "lbl": [0, -11, "middle"]},
    "36": {"x": 1090, "y": 520, "lbl": [0, -11, "middle"]},
    "37": {"x": 330,  "y": 100, "lbl": [-30, 5, "end"]},
    "38": {"x": 1040, "y": 100, "lbl": [-30, 5, "end"]},
    "39": {"x": 100,  "y": 620, "lbl": [30, 5, "start"]}
  },
  "gens": {
    "30": {"dir": "up"},
    "31": {"dir": "down"},
    "32": {"dir": "down"},
    "33": {"dir": "down"},
    "34": {"dir": "down"},
    "35": {"dir": "right"},
    "36": {"dir": "right"},
    "37": {"dir": "up"},
    "38": {"dir": "up"},
    "39": {"dir": "left"}
  },
  "routes": {}
}
/*LAYOUT-JSON-END*/
;
