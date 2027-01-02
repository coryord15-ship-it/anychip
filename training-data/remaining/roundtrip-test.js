"use strict";
/* Round-trip test harness: extracts the app's inline script (everything up to
   the RENDER section, which is the only part that touches the DOM at load),
   then drives buildModel -> JSON -> validateModel -> applyImport -> buildModel. */
const fs = require("fs");
const html = fs.readFileSync(process.env.HOME + "/workspace/ts-spaces/home-blueprint-designer-2/index.html", "utf8");
const m = html.match(/<script>([\s\S]*?)<\/script>/);
if (!m) { console.error("FAIL: no inline script found"); process.exit(1); }
const cut = m[1].indexOf("/* ============================== RENDER");
if (cut < 0) { console.error("FAIL: RENDER marker not found"); process.exit(1); }
const src = m[1].slice(0, cut);

const test = `
;(function(){
  var failures = 0;
  function assert(cond, msg){ if (cond) console.log("ok: " + msg); else { failures++; console.error("FAIL: " + msg); } }
  function deepEq(a, b){ return JSON.stringify(a) === JSON.stringify(b); }

  /* ---- Case 1: full design, accessibility answered "No" with feature
         selections still set (the old export dropped them) ---- */
  S.category = "postframe"; S.form = "Monitor Barn (raised center aisle)"; S.style = "farmhouse";
  S.tags = { "a-frame": true, "yurt": false };
  S.budget = 3450;
  S.household = { people:"5+", land:3.25, landUnit:"acres", facing:"West", water:"City water + sewer", garage:"Detached", second:"Shop / barn" };
  S.accessibility = false;
  S.accessFeatures = { stepfree:true, doors36:true, halls:false, curbless:true, grabbars:true, mainfloor:false };
  S.rooms = [
    { type:"living",  name:"Living Room",     w:16, d:14, x:0,   y:0 },
    { type:"kitchen", name:"Kitchen",         w:14, d:12, x:16,  y:0 },
    { type:"primary", name:"Primary Bedroom", w:14, d:13, x:0.5, y:14.5 },
    { type:"bath1",   name:"Primary Bath",    w:10, d:8,  x:30,  y:2.5 },
    { type:"office",  name:"Office / Den",    w:12, d:11, x:20,  y:15 }
  ];
  S.bath = { shower:"Curbless roll-in shower", tub:"No separate tub", sink:"Pedestal sink",
    fixtures:[ {id:"shower",label:"Shower",w:.38,h:.34,x:.1234,y:.0567},
               {id:"toilet",label:"Toilet",w:.20,h:.24,x:.031,y:.629},
               {id:"vanity",label:"Vanity",w:.42,h:.22,x:.551,y:.701} ] };
  S.kitchenFx = [ {id:"range",label:"Range",w:.20,h:.18,x:.021,y:.017},
                  {id:"sink",label:"Sink",w:.22,h:.18,x:.303,y:.024},
                  {id:"fridge",label:"Fridge",w:.16,h:.20,x:.819,y:.011},
                  {id:"island",label:"Island",w:.38,h:.20,x:.314,y:.552} ];
  S.lv = { closet:"Laundry", aps:[{x:12.345,y:6.789},{x:40.125,y:20.555}], omniFront:true, omniBack:false,
           cameras:{ frontDoor:true, driveway:false, backDoor:true, corners:false, secondBldg:true },
           drops:{ tv:true, office:false, doorbell:true } };
  var roomsBefore = JSON.parse(JSON.stringify(S.rooms));

  var m1 = buildModel(); delete m1.generated; delete m1.checks;
  var res = validateModel(JSON.parse(JSON.stringify(m1)));
  assert(res.ok, "validateModel accepts the app's own export");
  applyImport(res.state);
  assert(deepEq(S.rooms, roomsBefore), "room name/type/w/d and x/y positions identical after round-trip");
  assert(S.accessibility === false, "accessibility 'No' answer preserved");
  assert(deepEq(S.accessFeatures, { stepfree:true, doors36:true, halls:false, curbless:true, grabbars:true, mainfloor:false }),
         "accessibility feature selections preserved even when answer is No");
  var m2 = buildModel(); delete m2.generated; delete m2.checks;
  ["household","build","budget","accessibility","rooms","primaryBath","kitchen","lowVoltage"].forEach(function(k){
    assert(deepEq(m1[k], m2[k]), "export section identical after round-trip: " + k);
    if (!deepEq(m1[k], m2[k])) { console.error("  before: " + JSON.stringify(m1[k])); console.error("  after:  " + JSON.stringify(m2[k])); }
  });

  /* ---- Case 2: accessibility never answered (null) must stay unanswered ---- */
  S.accessibility = null;
  S.accessFeatures = { stepfree:true, doors36:false, halls:false, curbless:false, grabbars:true, mainfloor:true };
  var n1 = buildModel();
  var r2 = validateModel(JSON.parse(JSON.stringify(n1)));
  assert(r2.ok, "unanswered-accessibility export validates");
  applyImport(r2.state);
  assert(S.accessibility === null, "unanswered accessibility stays unanswered (not flipped to standard build)");
  assert(deepEq(S.accessFeatures, { stepfree:true, doors36:false, halls:false, curbless:false, grabbars:true, mainfloor:true }),
         "feature selections preserved when unanswered");

  /* ---- Case 3: accessibility Yes with a subset of features ---- */
  S.accessibility = true;
  S.accessFeatures = { stepfree:false, doors36:true, halls:false, curbless:false, grabbars:false, mainfloor:true };
  var y1 = buildModel();
  var r3 = validateModel(JSON.parse(JSON.stringify(y1)));
  applyImport(r3.state);
  assert(S.accessibility === true && deepEq(S.accessFeatures, { stepfree:false, doors36:true, halls:false, curbless:false, grabbars:false, mainfloor:true }),
         "accessibility Yes + subset of features round-trips");

  /* ---- Case 4: legacy v1 file (no 'answered' field) still imports ---- */
  var legacy = JSON.parse(JSON.stringify(y1)); delete legacy.accessibility.answered; legacy.accessibility.planned = false; legacy.accessibility.features = [];
  var r4 = validateModel(legacy);
  assert(r4.ok && r4.state.accessibility === false, "legacy file without 'answered' still imports as before");

  /* ---- Case 5: validation not weakened ---- */
  assert(!validateModel({ format:"nope", version:1, rooms:[] }).ok, "wrong format still rejected");
  assert(!validateModel({ format:"home-blueprint-model", version:99, rooms:[] }).ok, "newer version still rejected with its own message");
  assert(validateModel({ format:"home-blueprint-model", version:99, rooms:[] }).msg === IMPORT_NEWER, "newer-version message intact");
  assert(!validateModel({ format:"home-blueprint-model", version:1, rooms:[{ name:5, type:"living", widthFt:10, depthFt:10 }] }).ok, "malformed room still rejected");
  assert(!validateModel("string").ok, "non-object still rejected");
  assert(!validateModel({ format:"home-blueprint-model", version:1, rooms:[], accessibility:{ answered:"yes" } }).ok, "non-boolean 'answered' still rejected");

  console.log(failures === 0 ? "ROUNDTRIP: ALL PASS" : "ROUNDTRIP: " + failures + " FAILURE(S)");
  if (failures) process.exitCode = 1;
})();
`;
eval(src + test);
