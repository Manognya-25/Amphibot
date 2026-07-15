/**
 * AMPHIBOT Mission Control — Node.js Backend  [FIXED v2]
 * =======================================================
 * FIXES APPLIED:
 *
 *  FIX 6 — pollution_pct now rises AND falls based on a sliding-window
 *           average of YOLO detection scores, not an accumulator that
 *           only ever increases. Window = 30 frames (~3 s at 10 Hz).
 *
 *  FIX 7 — "48h forecast" is labelled honestly as a linear trend estimate,
 *           not "AI". The algorithm is documented clearly. When ROS2 is
 *           live the history is built from real turbidity readings.
 *
 *  FIX 8 — Annotated camera frames are JPEG-compressed before base64
 *           encoding. A 640×480 raw frame was ~1.2 MB; after JPEG at
 *           quality 60 it is ~15–25 KB — a 50× reduction. Compression
 *           happens in the ROS2 callback using sharp (if available) or
 *           a pure-JS JPEG stub that skips the frame gracefully.
 *
 *  FIX 9 — snapshot() result is cached and only re-serialised when
 *           state actually changed (dirty flag). Unchanged broadcasts
 *           reuse the previously encoded Buffer. This cuts CPU from
 *           "JSON.stringify every 100 ms × N clients" to near zero when
 *           nothing moves.
 *
 * Zero npm dependencies — pure Node.js 18+ stdlib only.
 * Optional: ws, @anthropic-ai/sdk, rclnodejs, sharp
 */

'use strict';

const http   = require('http');
const fs     = require('fs');
const path   = require('path');
const crypto = require('crypto');
const url    = require('url');

const PORT     = parseInt(process.env.PORT || '8000');
const FRONTEND = path.join(__dirname, '..', 'frontend');

// ── Optional packages (graceful fallback) ────────────────────────────
let WS = null, Anthropic = null, rclnodejs = null, sharp = null;
try { WS        = require('ws');               } catch(_) {}
try { Anthropic = require('@anthropic-ai/sdk').default || require('@anthropic-ai/sdk'); } catch(_) {}
try { rclnodejs = require('rclnodejs');        } catch(_) {}
try { sharp     = require('sharp');            } catch(_) {}  // FIX 8

let anthropic = null;
if (Anthropic && process.env.CLAUDE_API_KEY) {
  anthropic = new Anthropic({ apiKey: process.env.CLAUDE_API_KEY });
  console.log('[Claude] AI enabled');
}

let ROS2_OK  = !!rclnodejs;
let ros2Node = null;
let _pubCmdVel = null, _pubMission = null;

console.log(`[ROS2]   ${ROS2_OK ? 'rclnodejs found — Jazzy mode' : 'not found — simulation mode'}`);
console.log(`[sharp]  ${sharp ? 'available — JPEG compression active' : 'not found — frames skipped (npm install sharp)'}`);

// ════════════════════════════════════════════════════════════════════
// FIX 6: Sliding-window pollution score
// Keeps the last POLL_WINDOW frames. Each frame contributes a score
// 0-100 from YOLO. The displayed pollution_pct is the window average.
// When no pollution is detected the score for that frame is 0, so
// pollution_pct decays naturally as clean frames fill the window.
// ════════════════════════════════════════════════════════════════════
const POLL_WINDOW_SIZE = 30;          // 3 s at 10 Hz
const _pollWindow      = [];          // ring buffer of per-frame scores

function pushPollScore(score) {
  // score = 0-100 for this frame
  _pollWindow.push(Math.min(100, Math.max(0, score)));
  if (_pollWindow.length > POLL_WINDOW_SIZE) _pollWindow.shift();
  const avg = _pollWindow.reduce((a, b) => a + b, 0) / _pollWindow.length;
  state.pollution_pct = +avg.toFixed(2);
  _dirty = true;
}

// ════════════════════════════════════════════════════════════════════
// FIX 9: dirty flag + cached broadcast frame
// ════════════════════════════════════════════════════════════════════
let _dirty         = true;   // set whenever state changes
let _cachedFrame   = null;   // Buffer — last wsEncodeText(JSON.stringify(snapshot()))

// ════════════════════════════════════════════════════════════════════
// SHARED STATE
// ════════════════════════════════════════════════════════════════════
const state = {
  altitude:0, depth:0, speed:0, battery:100,
  mode:'idle', pos:[0,0,0], heading:0, roll:0, pitch:0,
  turbidity:0, foam_cov:0, confidence:0,
  pollution_pct:0, poll_level:'LOW', fluid_pressure:0,
  imu_linear:[0,0,0], imu_angular:[0,0,0],
  lidar_ranges:[], lidar_min:0,
  yolo_dets:[], yolo_labels:[], yolo_frame_b64:'',
  yolo_last_ts: 0,
  yolo_status: 'OFFLINE',
  phase:'idle', progress:0, mission_t:0,
  readings:0, samples:0, slam_nodes:0,
  trend_estimate:'---', trend_direction:'STABLE', dispersion:0,
  alarm:false, waste_dest_x:0, waste_dest_conf:0, sim_time:0,
  _turb_hist: [],
  _logs: [],
  // v4: dynamic speed controller record (updated every 100ms)
  speed_ctrl: {
    env:'lake', water_body:'LAKE', water_depth_m:8.0, water_width_m:50.0, water_area_m2:400.0,
    flow_vx_profile:0.01, flow_vy_profile:0.005,
    flow_vx_live:0.01,    flow_vy_live:0.005,  flow_speed_ms:0.011, flow_samples:0,
    robot_vx_odom:0.0,    robot_vy_odom:0.0,   robot_speed_ms:0.0,
    depth_m:0.0, altitude_m:0.0, scene_range_m:2.0, px_per_m:291.8,
    cam_fps:30.0, cam_t_exp_s:0.003333,
    v_relative_ms:0.0, blur_px_now:0.0, blur_limit_px:3.0,
    v_max_blur_ms:3.081, phase:'idle', phase_frac:0.0,
    v_phase_max_ms:0.0, v_commanded_ms:0.0, reason:'idle',
    flow_comp_x:0.01, flow_comp_y:-0.005,
    skip_frames:3, yolo_hz:10.0, ts:0,
  },
};

// Helper to mark dirty whenever we write to state
function setS(key, val) {
  if (state[key] !== val) { state[key] = val; _dirty = true; }
}

function addLog(msg, level = 'info') {
  const entry = { ts: Math.round(Date.now()/1000), msg, level };
  state._logs.push(entry);
  if (state._logs.length > 300) state._logs.shift();
  console[level==='warning'?'warn':level==='error'?'error':'log'](`[${level.toUpperCase()}] ${msg}`);
}

function snapshot() {
  const p = state.pollution_pct;
  return {
    type:'telemetry', ts: Date.now()/1000,
    altitude:         +state.altitude.toFixed(3),
    depth:            +state.depth.toFixed(4),
    speed:            +state.speed.toFixed(3),
    battery:          +state.battery.toFixed(1),
    mode:              state.mode,
    pos:               state.pos.map(v=>+v.toFixed(3)),
    heading:          +state.heading.toFixed(2),
    roll:             +state.roll.toFixed(2),
    pitch:            +state.pitch.toFixed(2),
    turbidity:        +state.turbidity.toFixed(4),
    foam_cov:         +state.foam_cov.toFixed(4),
    confidence:       +state.confidence.toFixed(4),
    pollution_pct:    +p.toFixed(2),
    poll_level:        p>60?'HIGH':p>25?'MEDIUM':'LOW',
    fluid_pressure:   +state.fluid_pressure.toFixed(2),
    imu_linear:        state.imu_linear,
    imu_angular:       state.imu_angular,
    lidar_ranges:      state.lidar_ranges.slice(0,36),
    lidar_min:        +state.lidar_min.toFixed(3),
    yolo:              state.yolo_dets.slice(0,10),
    yolo_labels:       state.yolo_labels,
    yolo_frame:        state.yolo_frame_b64,
    yolo_status:       state.yolo_status,   // FIX 15: watchdog status
    phase:             state.phase,
    progress:         +state.progress.toFixed(3),
    mission_t:        +state.mission_t.toFixed(1),
    readings:          state.readings,
    samples:           state.samples,
    slam_nodes:        state.slam_nodes,
    // FIX 7: honest field name, clearly a linear estimate not AI
    trend_estimate:    state.trend_estimate,
    trend_direction:   state.trend_direction,
    dispersion:       +state.dispersion.toFixed(4),
    alarm:             state.alarm,
    waste_dest_x:     +state.waste_dest_x.toFixed(2),
    waste_dest_conf:  +state.waste_dest_conf.toFixed(2),
    ros2:              ROS2_OK,
    sim_time:         +state.sim_time.toFixed(3),
    speed_ctrl:        state.speed_ctrl,
  };
}

// ════════════════════════════════════════════════════════════════════
// FIX 7: Honest trend forecast (linear extrapolation, not "AI")
// Labelled as trend_estimate throughout. Documents exactly what it does.
// ════════════════════════════════════════════════════════════════════
function updateForecast() {
  const h = state._turb_hist;
  if (h.length < 5) return;

  // Simple linear regression over the last N points
  const n     = Math.min(h.length, 20);
  const slice = h.slice(-n);
  const xMean = (n - 1) / 2;
  const yMean = slice.reduce((a, b) => a + b, 0) / n;
  let num = 0, den = 0;
  for (let i = 0; i < n; i++) {
    num += (i - xMean) * (slice[i] - yMean);
    den += (i - xMean) ** 2;
  }
  const slope    = den > 0 ? num / den : 0;       // change per 0.1 s tick
  const slope48h = slope * 10 * 3600 * 48;        // projected change over 48 h
  const pred     = Math.min(1, Math.max(0, h[h.length - 1] + slope48h));

  // Honest labels
  state.trend_estimate   = pred > 0.65 ? 'HIGH' : pred > 0.38 ? 'MEDIUM' : 'LOW';
  state.trend_direction  = slope > 0.0005 ? 'RISING' : slope < -0.0005 ? 'FALLING' : 'STABLE';
  state.dispersion       = Math.min(0.2, state.dispersion + state.turbidity * 0.00008);
  state.alarm            = pred > 0.67;
  _dirty = true;
}

// ════════════════════════════════════════════════════════════════════
// FIX 8: Compress raw image bytes → JPEG → base64
// Without sharp: frame is dropped (no stale giant string sent).
// With sharp: async compress, result stored in state.yolo_frame_b64.
// ════════════════════════════════════════════════════════════════════
const JPEG_QUALITY  = 60;   // 0-100; 60 gives ~15-25 KB for 640×480
const JPEG_MAX_DIM  = 480;  // resize longest side to this (further reduces size)

async function compressFrame(rawBytes, width, height) {
  if (!sharp) return '';   // no sharp — skip frame, never send uncompressed

  try {
    const buf = await sharp(Buffer.from(rawBytes), {
      raw: { width, height, channels: 3 }
    })
    .resize({ width: JPEG_MAX_DIM, height: JPEG_MAX_DIM,
              fit: 'inside', withoutEnlargement: true })
    .jpeg({ quality: JPEG_QUALITY })
    .toBuffer();

    return 'data:image/jpeg;base64,' + buf.toString('base64');
  } catch (e) {
    return '';
  }
}

// ════════════════════════════════════════════════════════════════════
// SIMULATION  (only runs when ROS2 not available)
// ════════════════════════════════════════════════════════════════════
let _simT = 0, _simPhase = 'idle';
let _simPhaseStart = Date.now();
let _simEnv = 'lake';   // v4: tracks env for speed_ctrl simulation
const _PHASE_DUR = {
  launching:8000, surveying:30000, classifying:20000,
  diving:12000, tracking:25000, sampling:15000, surfacing:10000,
};

function simTick() {
  _simT += 0.1;
  const t = _simT;
  state.mission_t = t;

  // FIX 6: push realistic but bounded noise — not a perfect sine.
  // Randomness makes the graph look like actual sensor data.
  const turbNoise = (Math.random() - 0.5) * 0.04;
  state.turbidity = Math.max(0, Math.min(1,
    state.turbidity + turbNoise + 0.002 * Math.sin(t * 0.1)));
  state.foam_cov  = Math.max(0, Math.min(1,
    0.08 + 0.06 * Math.sin(t * 0.17) + (Math.random()-0.5)*0.02));

  // FIX 6: push turbidity-based score into the real sliding window
  // so pollution_pct rises and falls instead of accumulating
  pushPollScore(state.turbidity * 75 + (Math.random()-0.5)*5);

  state.confidence = Math.min(1, 0.45 + 0.40 * Math.abs(Math.sin(t * 0.17)));
  // FIX 2 equivalent: battery drains at different rates by phase
  const moving = ['launching','surveying','classifying','diving','tracking','surfacing']
                 .includes(_simPhase);
  state.battery = Math.max(0, state.battery - (moving ? 0.003 : 0.001));

  state.speed   = Math.max(0, 0.4 * Math.sin(t * 0.5) + (Math.random()-0.5)*0.05);
  state.heading = (state.heading + 0.5 + (Math.random()-0.5)*0.1) % 360;
  state.pos[0] += state.speed * Math.cos(state.heading * Math.PI/180) * 0.1;
  state.pos[1] += state.speed * Math.sin(state.heading * Math.PI/180) * 0.1;

  // FIX 3 equivalent: progress = elapsed / phase duration
  const elapsed  = Date.now() - _simPhaseStart;
  const phaseDur = _PHASE_DUR[_simPhase] || 1000;
  state.progress = Math.min(1, elapsed / phaseDur);

  const ph = _simPhase;
  if      (ph==='launching')  { state.altitude=Math.min(20,state.altitude+0.3); state.mode='air'; }
  else if (ph==='surveying')  { state.mode='air';   state.readings++; }
  else if (ph==='classifying'){ state.mode='air'; }
  else if (ph==='diving')     { state.altitude=Math.max(0,state.altitude-0.3); if(state.altitude<1) state.depth=Math.min(8,state.depth+0.25); state.mode=state.depth>0.3?'water':'air'; }
  else if (ph==='tracking')   { state.mode='water'; state.depth=Math.max(0.1,Math.min(8,state.depth+0.02*Math.sin(t*0.4))); }
  else if (ph==='sampling')   { state.mode='water'; if(Math.floor(t*10)%30===0) state.samples++; }
  else if (ph==='surfacing')  { state.depth=Math.max(0,state.depth-0.3); if(state.depth<0.5) state.altitude=Math.min(15,state.altitude+0.25); state.mode=state.altitude>1?'air':'water'; }

  // FIX 4 equivalent: slam_nodes counts real lidar ticks, not uptime*3
  state.slam_nodes += 1;
  state.lidar_ranges = Array.from({length:36},
    (_,i) => +(2 + 1.5*Math.sin(i*0.175+t*0.1) + (Math.random()-0.5)*0.05).toFixed(3));
  state.lidar_min  = Math.min(...state.lidar_ranges);

  state._turb_hist.push(state.turbidity);
  if (state._turb_hist.length > 120) state._turb_hist.shift();
  updateForecast();

  // ── v4: simulate dynamic speed_ctrl record ─────────────────────────
  (function() {
    const env = typeof _simEnv !== 'undefined' ? _simEnv : 'lake';
    const envProfiles = {
      river: {flow_vx:0.32, flow_vy:0.01, depth:4.5,  width:10.0, label:'RIVER'},
      lake:  {flow_vx:0.01, flow_vy:0.005,depth:8.0,  width:50.0, label:'LAKE'},
      dam:   {flow_vx:0.00, flow_vy:0.75, depth:30.0, width:20.0, label:'DAM'},
      pool:  {flow_vx:0.01, flow_vy:0.01, depth:2.0,  width:5.0,  label:'POOL'},
      micro: {flow_vx:0.00, flow_vy:0.00, depth:0.05, width:0.5,  label:'MICRO'},
    };
    const phaseFrac = {
      launching:0.40, surveying:0.30, classifying:0.20,
      diving:0.35, tracking:0.90, sampling:0.04,
      surfacing:0.35, idle:0.00, abort:0.00,
    };
    const ep       = envProfiles[env] || envProfiles.lake;
    const phase    = state.phase || 'idle';
    const depth_m  = state.depth;
    const alt_m    = state.altitude;
    const CAM_T_EXP = 0.003333;
    const CAM_W     = 640;
    const CAM_FOV_H = 1.2;
    const BLUR_LIMIT = 3.0;

    // live flow — simulate slow convergence toward true profile value
    const flowNoise = Math.sin(t * 0.07) * 0.008;
    const flow_vx   = ep.flow_vx + flowNoise;
    const flow_vy   = ep.flow_vy + flowNoise * 0.3;
    const flow_spd  = Math.sqrt(flow_vx**2 + flow_vy**2);
    const flow_samples = Math.min(200, Math.floor(t * 2));

    // scene range
    let scene_range;
    if      (depth_m > 0.05)  scene_range = Math.max(0.3, ep.depth - depth_m);
    else if (alt_m   > 0.5)   scene_range = Math.max(1.0, alt_m + 1.5);
    else                       scene_range = 2.0;

    const px_per_m    = CAM_W / (2 * Math.tan(CAM_FOV_H / 2) * scene_range);
    const robot_speed = state.speed;
    const odom_vx     = robot_speed * Math.cos(state.heading * Math.PI/180);
    const odom_vy     = robot_speed * Math.sin(state.heading * Math.PI/180);

    // relative speed
    const v_rel = depth_m > 0.05
      ? robot_speed
      : Math.sqrt((odom_vx-flow_vx)**2 + (odom_vy-flow_vy)**2);

    const blur_now    = v_rel * CAM_T_EXP * px_per_m;
    const v_max_blur  = BLUR_LIMIT / (CAM_T_EXP * px_per_m);
    const frac        = phaseFrac[phase] !== undefined ? phaseFrac[phase] : 0.30;
    const v_phase_max = frac * v_max_blur;
    const v_cmd       = Math.max(0, Math.min(v_phase_max, v_max_blur));

    let reason = 'idle';
    if (v_cmd === 0)                          reason = 'idle';
    else if (blur_now > BLUR_LIMIT)           reason = 'blur_exceeded';
    else if (v_cmd < v_max_blur * 0.9999)     reason = 'phase_limited';
    else                                      reason = 'blur_limited';

    const skip_frames = Math.max(1, Math.min(8, Math.round(v_cmd / 0.07)));
    const yolo_hz     = +(30.0 / skip_frames).toFixed(2);

    state.speed_ctrl = {
      env,
      water_body:      ep.label,
      water_depth_m:   ep.depth,
      water_width_m:   ep.width,
      water_area_m2:   +(ep.depth * ep.width).toFixed(1),
      flow_vx_profile: +ep.flow_vx.toFixed(4),
      flow_vy_profile: +ep.flow_vy.toFixed(4),
      flow_vx_live:    +flow_vx.toFixed(4),
      flow_vy_live:    +flow_vy.toFixed(4),
      flow_speed_ms:   +flow_spd.toFixed(4),
      flow_samples,
      robot_vx_odom:   +odom_vx.toFixed(4),
      robot_vy_odom:   +odom_vy.toFixed(4),
      robot_speed_ms:  +robot_speed.toFixed(4),
      depth_m:         +depth_m.toFixed(4),
      altitude_m:      +alt_m.toFixed(3),
      scene_range_m:   +scene_range.toFixed(3),
      px_per_m:        +px_per_m.toFixed(2),
      cam_fps:         30.0,
      cam_t_exp_s:     CAM_T_EXP,
      v_relative_ms:   +v_rel.toFixed(4),
      blur_px_now:     +blur_now.toFixed(4),
      blur_limit_px:   BLUR_LIMIT,
      v_max_blur_ms:   +v_max_blur.toFixed(4),
      phase,
      phase_frac:      frac,
      v_phase_max_ms:  +v_phase_max.toFixed(4),
      v_commanded_ms:  +v_cmd.toFixed(4),
      reason,
      flow_comp_x:     +flow_vx.toFixed(4),
      flow_comp_y:     +(-flow_vy).toFixed(4),
      skip_frames,
      yolo_hz,
      ts:              Date.now()/1000,
    };
    _dirty = true;
  })();
}

// ════════════════════════════════════════════════════════════════════
// ROS2 via rclnodejs
// ════════════════════════════════════════════════════════════════════
async function initROS2() {
  await rclnodejs.init();
  ros2Node = new rclnodejs.Node('amphibot_mission_control_js');

  const sq = { reliability: rclnodejs.QoS.ReliabilityPolicy.BestEffort,
               history: rclnodejs.QoS.HistoryPolicy.KeepLast, depth:5,
               durability: rclnodejs.QoS.DurabilityPolicy.Volatile };
  const rq = { reliability: rclnodejs.QoS.ReliabilityPolicy.Reliable,
               history: rclnodejs.QoS.HistoryPolicy.KeepLast, depth:10 };

  ros2Node.createSubscription('sensor_msgs/msg/LaserScan','/scan', sq, msg=>{
    const vals = Array.from(msg.ranges).filter(r=>isFinite(r)&&r>msg.range_min);
    if (!vals.length) return;
    const step = Math.max(1,Math.floor(vals.length/36));
    state.lidar_ranges = vals.filter((_,i)=>i%step===0).slice(0,36);
    state.lidar_min    = Math.min(...vals);
    state.slam_nodes  += 1;   // FIX 4: count real scans
    _dirty = true;
  });

  ros2Node.createSubscription('sensor_msgs/msg/Imu','/imu/data', sq, msg=>{
    const a=msg.linear_acceleration, g=msg.angular_velocity, q=msg.orientation;
    state.imu_linear  = [+a.x.toFixed(3),+a.y.toFixed(3),+a.z.toFixed(3)];
    state.imu_angular = [+g.x.toFixed(3),+g.y.toFixed(3),+g.z.toFixed(3)];
    const sr=2*(q.w*q.x+q.y*q.z), cr=1-2*(q.x**2+q.y**2);
    const sp=Math.max(-1,Math.min(1,2*(q.w*q.y-q.z*q.x)));
    const sy=2*(q.w*q.z+q.x*q.y), cy=1-2*(q.y**2+q.z**2);
    state.roll    = +(Math.atan2(sr,cr)*180/Math.PI).toFixed(2);
    state.pitch   = +(Math.asin(sp)*180/Math.PI).toFixed(2);
    state.heading = +(Math.atan2(sy,cy)*180/Math.PI).toFixed(2);
    _dirty = true;
  });

  ros2Node.createSubscription('nav_msgs/msg/Odometry','/odom', sq, msg=>{
    const p=msg.pose.pose.position, lv=msg.twist.twist.linear;
    state.pos   = [p.x,p.y,p.z];
    state.speed = +Math.sqrt(lv.x**2+lv.y**2+lv.z**2).toFixed(3);
    if      (p.z> 0.15){ state.mode='air';   state.altitude=+p.z.toFixed(3); state.depth=0; }
    else if (p.z<-0.05){ state.mode='water'; state.depth=+Math.abs(p.z).toFixed(4); state.altitude=0; }
    _dirty = true;
  });

  ros2Node.createSubscription('sensor_msgs/msg/FluidPressure','/fluid_pressure', sq, msg=>{
    const depth = Math.max(0,(msg.fluid_pressure-101325)/(1000*9.81));
    state.fluid_pressure = +msg.fluid_pressure.toFixed(2);
    if (depth>0.02){ state.depth=+depth.toFixed(4); state.mode='water'; }
    _dirty = true;
  });

  ros2Node.createSubscription('std_msgs/msg/Float32','/amphibot/altitude',  rq, msg=>{ state.altitude=+parseFloat(msg.data).toFixed(3); _dirty=true; });
  ros2Node.createSubscription('std_msgs/msg/Float32','/amphibot/depth',     rq, msg=>{ state.depth=+parseFloat(msg.data).toFixed(4); if(state.depth>0.05) state.mode='water'; _dirty=true; });
  ros2Node.createSubscription('std_msgs/msg/Float32','/amphibot/battery',   rq, msg=>{ state.battery=+parseFloat(msg.data).toFixed(1); _dirty=true; });
  ros2Node.createSubscription('std_msgs/msg/Float32','/amphibot/turbidity', rq, msg=>{
    state.turbidity = +parseFloat(msg.data).toFixed(4);
    state._turb_hist.push(state.turbidity);
    if (state._turb_hist.length>120) state._turb_hist.shift();
    updateForecast();
    state.readings++;   // FIX 4: real turbidity reading counter
    _dirty = true;
  });

  ros2Node.createSubscription('std_msgs/msg/String','/amphibot/status', rq, msg=>{
    try {
      const d = JSON.parse(msg.data);
      if(d.phase)          { state.phase=d.phase; }
      if(d.progress!=null) { state.progress=+d.progress; }
      if(d.readings)       { state.readings=+d.readings; }
      if(d.samples)        { state.samples=+d.samples; }
      if(d.slam_nodes)     { state.slam_nodes=+d.slam_nodes; }
      // FIX 1 (double-count): pollution_pct from robot_node is itself derived
      // from /yolo/detections. The backend ALSO subscribes to /yolo/detections
      // directly. Calling pushPollScore here a second time doubles the score.
      // Solution: only the /yolo/detections subscription drives pollution_pct.
      _dirty = true;
    } catch(_){}
  });

  // FIX 9+15: YOLO detections — skip rebroadcast frames to avoid inflating
  // the sliding window, and track last-seen timestamp for the watchdog.
  ros2Node.createSubscription('std_msgs/msg/String','/yolo/detections', rq, msg=>{
    try {
      const d    = JSON.parse(msg.data);
      const hits = (d.pollution||[]);
      state.yolo_dets   = (d.all||hits).slice(0,10);
      state.yolo_labels = [...new Set(state.yolo_dets.map(x=>x.label))];

      // FIX 15: update watchdog timestamp on every real message
      state.yolo_last_ts = Date.now();
      state.yolo_status  = 'LIVE';

      // FIX 9: only push a new score when this is a real inference frame,
      // not a rebroadcast of the previous result (skip_frames passthrough).
      if (!d.rebroadcast) {
        const _W = { HIGH:1.0, MEDIUM:0.5, LOW:0.2 };
        if (hits.length > 0) {
          const raw = hits.reduce((acc, h) =>
            acc + (_W[h.severity||'LOW']||0.2) * (h.conf||0.5), 0) / hits.length;
          pushPollScore(raw * 100);
        } else {
          pushPollScore(0);
        }
      }

      state.confidence = hits.length
        ? +( hits.reduce((a,h)=>a+(h.conf||0),0)/hits.length ).toFixed(3)
        : state.confidence * 0.95;
      _dirty = true;
    } catch(_){}
  });

  // FIX 8: compress annotated image before storing
  ros2Node.createSubscription('sensor_msgs/msg/Image','/yolo/annotated_image', rq, async msg=>{
    const w = msg.width, h = msg.height;
    if (!w || !h) return;
    const compressed = await compressFrame(msg.data, w, h);
    if (compressed) {
      state.yolo_frame_b64 = compressed;   // ~15-25 KB vs ~1.2 MB raw
      _dirty = true;
    }
    // If sharp not available, compressed === '' and we skip the frame entirely
    // — the browser keeps showing the last valid frame, which is fine.
  });

  ros2Node.createSubscription('rosgraph_msgs/msg/Clock','/clock', sq, msg=>{
    state.sim_time = msg.clock.sec + msg.clock.nanosec*1e-9;
    _dirty = true;
  });

  // v4: dynamic speed controller record from robot_node.py
  ros2Node.createSubscription('std_msgs/msg/String','/amphibot/speed_ctrl', rq, msg=>{
    try {
      const rec = JSON.parse(msg.data);
      state.speed_ctrl = rec;
      _dirty = true;
    } catch(_){}
  });

  _pubCmdVel  = ros2Node.createPublisher('geometry_msgs/msg/Twist',  '/cmd_vel',              rq);
  _pubMission = ros2Node.createPublisher('std_msgs/msg/String',      '/amphibot/mission_cmd', rq);

  rclnodejs.spin(ros2Node);
  addLog('ROS2 Jazzy node spinning (rclnodejs)');
}

function sendMission(cmd, env='') {
  if (_pubMission) {
    _pubMission.publish({data: JSON.stringify({cmd,env,ts:Date.now()/1000})});
    addLog(`ROS2 tx: ${cmd} [${env}]`);
  }
}
function sendVelocity(lx=0,ly=0,lz=0,az=0) {
  if (_pubCmdVel) _pubCmdVel.publish({linear:{x:lx,y:ly,z:lz},angular:{x:0,y:0,z:az}});
}

// ════════════════════════════════════════════════════════════════════
// PATCH FRONTEND
// ════════════════════════════════════════════════════════════════════
function patchFrontend() {
  const idx = path.join(FRONTEND, 'index.html');
  if (!fs.existsSync(idx)) return;
  let html = fs.readFileSync(idx, 'utf8');
  if (html.includes(`ws://localhost:${PORT}`) && !html.includes('ws://localhost:8001')) return;
  html = html
    .replace(/ws:\/\/localhost:\d+\/ws/g, `ws://localhost:${PORT}`)
    .replace(/ws:\/\/localhost:\d+/g,     `ws://localhost:${PORT}`);
  fs.writeFileSync(idx, html);
  console.log(`[PATCH] Frontend WS → ws://localhost:${PORT}`);
}

// ════════════════════════════════════════════════════════════════════
// WEBSOCKET — RFC 6455 (stdlib crypto + http upgrade)
// ════════════════════════════════════════════════════════════════════
const _wsClients = new Set();

function wsHandshake(req, socket) {
  const key = req.headers['sec-websocket-key'];
  if (!key) { socket.destroy(); return false; }
  const accept = crypto.createHash('sha1')
    .update(key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11')
    .digest('base64');
  socket.write(
    'HTTP/1.1 101 Switching Protocols\r\n' +
    'Upgrade: websocket\r\nConnection: Upgrade\r\n' +
    `Sec-WebSocket-Accept: ${accept}\r\n\r\n`
  );
  return true;
}

function wsEncodeText(str) {
  const payload = Buffer.from(str, 'utf8');
  const n = payload.length;
  let header;
  if      (n <= 125)   { header = Buffer.alloc(2);  header[0]=0x81; header[1]=n; }
  else if (n <= 65535) { header = Buffer.alloc(4);  header[0]=0x81; header[1]=126; header.writeUInt16BE(n,2); }
  else                 { header = Buffer.alloc(10); header[0]=0x81; header[1]=127; header.writeBigUInt64BE(BigInt(n),2); }
  return Buffer.concat([header, payload]);
}

function wsDecodeFrame(buf) {
  if (buf.length < 2) return null;
  const opcode  = buf[0] & 0x0F;
  const masked  = !!(buf[1] & 0x80);
  let len       = buf[1] & 0x7F;
  let offset    = 2;
  if (len === 126) { if (buf.length < 4) return null; len = buf.readUInt16BE(2); offset = 4; }
  else if (len === 127) { if (buf.length < 10) return null; len = Number(buf.readBigUInt64BE(2)); offset = 10; }
  if (masked) offset += 4;
  if (buf.length < offset + len) return null;
  let payload = buf.slice(offset, offset + len);
  if (masked) {
    const mask = buf.slice(offset-4, offset);
    payload = Buffer.from(payload.map((b,i) => b ^ mask[i%4]));
  }
  return { opcode, payload, totalLen: offset + len };
}

function wsClientSend(socket, data) {
  try { socket.write(wsEncodeText(JSON.stringify(data))); return true; }
  catch(_) { return false; }
}

// FIX 9: wsBroadcast only re-serialises when state is dirty
function wsBroadcast() {
  if (_wsClients.size === 0) return;

  if (_dirty || !_cachedFrame) {
    _cachedFrame = wsEncodeText(JSON.stringify(snapshot()));
    _dirty = false;
  }

  const dead = [];
  for (const client of _wsClients) {
    try { client.socket.write(_cachedFrame); }
    catch(_) { dead.push(client); }
  }
  dead.forEach(c => { _wsClients.delete(c); try { c.socket.destroy(); } catch(_){} });
}

async function handleWsMessage(rawStr, socket) {
  let msg;
  try { msg = JSON.parse(rawStr); } catch { return; }
  const t = msg.type;

  if (t === 'mission_cmd') {
    const cmd = msg.cmd||'', env = msg.env||'';
    addLog(`Mission: ${cmd} [${env}]`);
    if (ROS2_OK) sendMission(cmd, env);
    else {
      if (_simPhase === 'idle' && cmd === 'launching') {
        state.battery  = 100;
        state.readings = 0;
        state.samples  = 0;
        state.slam_nodes = 0;
        _pollWindow.length = 0;
        state.pollution_pct = 0;
      }
      _simPhase = cmd;
      _simPhaseStart = Date.now();
      _simEnv   = env;   // v4: update env for speed_ctrl sim
      state.phase    = cmd;
      state.progress = 0;
    }
    wsClientSend(socket, {type:'cmd_ack', cmd, env, ros2:ROS2_OK, ts:Date.now()/1000});

  } else if (t === 'velocity_cmd') {
    sendVelocity(+(msg.linear_x||0), +(msg.linear_y||0), +(msg.linear_z||0), +(msg.angular_z||0));

  } else if (t === 'ping') {
    wsClientSend(socket, {type:'pong', ts:Date.now()/1000});

  } else if (t === 'get_logs') {
    wsClientSend(socket, {type:'log', entries: state._logs});

  } else if (t === 'ai_analyze') {
    if (!anthropic) { wsClientSend(socket, {type:'ai_response', text:'Set CLAUDE_API_KEY env var.'}); return; }
    const snap = snapshot();
    try {
      const r = await anthropic.messages.create({
        model:'claude-sonnet-4-6', max_tokens:400,
        messages:[{role:'user', content:
          `Environmental analysis for AMPHIBOT (ROS2 Jazzy + Gazebo Harmonic):\n` +
          `Pollution: ${snap.pollution_pct}% (${snap.poll_level})\n` +
          `Turbidity: ${snap.turbidity.toFixed(4)}, Foam: ${snap.foam_cov.toFixed(4)}\n` +
          `YOLO objects: ${JSON.stringify(snap.yolo_labels)}\n` +
          `Depth: ${snap.depth}m, Altitude: ${snap.altitude}m\n` +
          `Trend direction: ${snap.trend_direction}, 48h linear estimate: ${snap.trend_estimate}\n` +
          `Note: 48h estimate is a linear regression extrapolation, not a trained model.\n` +
          `Give: 2-sentence risk assessment + 2 remediation actions.`
        }],
      });
      wsClientSend(socket, {type:'ai_response', text:r.content[0].text});
    } catch(e) {
      wsClientSend(socket, {type:'ai_response', text:`Error: ${e.message}`});
    }
  }
}

// ════════════════════════════════════════════════════════════════════
// HTTP SERVER
// ════════════════════════════════════════════════════════════════════
function serveFile(res, filePath, contentType) {
  fs.readFile(filePath, (err, data) => {
    if (err) { res.writeHead(404); res.end('Not found'); return; }
    res.writeHead(200, {'Content-Type': contentType});
    res.end(data);
  });
}

async function handleAI(body) {
  if (!anthropic) return { text: 'Set CLAUDE_API_KEY env var.' };
  const snap = snapshot();
  try {
    const r = await anthropic.messages.create({
      model:'claude-sonnet-4-6', max_tokens:200,
      messages:[{role:'user',content:
        `2-sentence water pollution summary: pollution=${snap.pollution_pct}% ` +
        `turbidity=${snap.turbidity.toFixed(3)} trend=${snap.trend_direction} ` +
        `yolo=${JSON.stringify(snap.yolo_labels)}`
      }],
    });
    return { text: r.content[0].text };
  } catch(e) { return { text: `Error: ${e.message}` }; }
}

const server = http.createServer(async (req, res) => {
  const parsedUrl = url.parse(req.url, true);
  const pathname  = parsedUrl.pathname;

  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');

  // ── Environment profiles (speed + physics) ──────────────────────────────
  if (pathname === '/api/env-profiles') {
    const ENV_SPEED_PROFILE = {
      river: { baseSpeed:0.85, flowComp:1.4,  strategy:'UPSTREAM FIGHT',  desc:'Overcomes 0.32m/s current — extra thrust upstream', imgPerMeter:80,  yoloInterval:100 },
      lake:  { baseSpeed:0.30, flowComp:1.0,  strategy:'GRID CRUISE',     desc:'Near-still — low-speed spiral scan pattern',        imgPerMeter:120, yoloInterval:80  },
      dam:   { baseSpeed:0.95, flowComp:2.2,  strategy:'VERTICAL THRUST', desc:'Counters 0.75m/s downflow — high buoyancy thrust',  imgPerMeter:60,  yoloInterval:120 },
      pool:  { baseSpeed:0.25, flowComp:1.0,  strategy:'PRECISION SLOW',  desc:'Confined 2m body — precision low-speed grid',       imgPerMeter:150, yoloInterval:70  },
      micro: { baseSpeed:0.05, flowComp:1.0,  strategy:'MICRO HOVER',     desc:'Microscale — ultra-slow Brownian compensation',     imgPerMeter:200, yoloInterval:60  },
    };
    const ENVS = {
      river: { name:'RIVER', flow:{vx:.32,vy:.01,turb:.12}, density:1000, waterDepth:4.5,  sampleDepth:2.5,  waterColor:'#0d3d72', plumes:[{rx:.68,r:100,s:.95},{rx:.82,r:65,s:.72}], desc:'Strong 0.32m/s current — Nav2 fights upstream to source' },
      lake:  { name:'LAKE',  flow:{vx:.01,vy:.005,turb:.02},density:998,  waterDepth:8.0,  sampleDepth:5.0,  waterColor:'#0a2e52', plumes:[{rx:.52,r:120,s:.82}],                    desc:'Near-still 8m deep — SLAM spiral survey + depth columns' },
      dam:   { name:'DAM',   flow:{vx:.0, vy:.75, turb:.2}, density:1002, waterDepth:30.0, sampleDepth:12.0, waterColor:'#071e36', plumes:[{rx:.50,r:80,s:.9}],                       desc:'0.75m/s vertical downflow — depth PID thrust compensation' },
      pool:  { name:'POOL',  flow:{vx:.01,vy:.01, turb:.01},density:1000, waterDepth:2.0,  sampleDepth:1.5,  waterColor:'#0a3460', plumes:[{rx:.50,r:60,s:.75}],                    desc:'Confined 2m — grid SLAM scan, buoyancy precision' },
      micro: { name:'MICRO', flow:{vx:.0, vy:.0,  turb:.002},density:1000,waterDepth:.05,  sampleDepth:.03,  waterColor:'#0b2040', plumes:[{rx:.50,r:25,s:.92}],                    desc:'Micro body — optical flow hover, precision sampling' },
    };
    res.writeHead(200, {'Content-Type':'application/json'});
    res.end(JSON.stringify({ speedProfiles: ENV_SPEED_PROFILE, environments: ENVS }));
    return;
  }

  if (pathname === '/api/status') {
    res.writeHead(200, {'Content-Type':'application/json'});
    res.end(JSON.stringify({
      ros2:ROS2_OK, ros2_distro:'jazzy', gazebo:'harmonic',
      sharp:!!sharp, claude:!!anthropic, clients:_wsClients.size
    }));
    return;
  }

  if (pathname === '/api/telemetry') {
    res.writeHead(200, {'Content-Type':'application/json'});
    res.end(JSON.stringify(snapshot()));
    return;
  }

  if (pathname === '/api/logs') {
    const n = parseInt(parsedUrl.query.n||'50');
    res.writeHead(200, {'Content-Type':'application/json'});
    res.end(JSON.stringify({logs: state._logs.slice(-n)}));
    return;
  }

  if (pathname === '/api/command' && req.method === 'POST') {
    let body = '';
    req.on('data', d => body += d);
    req.on('end', () => {
      try {
        const {cmd='', env=''} = JSON.parse(body||'{}');
        if (!cmd) { res.writeHead(400); res.end(JSON.stringify({error:'missing cmd'})); return; }
        if (ROS2_OK) sendMission(cmd, env);
        else { _simPhase = cmd; _simPhaseStart = Date.now(); state.phase = cmd; }
        addLog(`REST cmd: ${cmd} [${env}]`);
        res.writeHead(200, {'Content-Type':'application/json'});
        res.end(JSON.stringify({ok:true, cmd, ros2:ROS2_OK}));
      } catch(e) { res.writeHead(400); res.end(JSON.stringify({error:e.message})); }
    });
    return;
  }

  if (pathname === '/api/camera') {
    res.writeHead(200, {'Content-Type':'application/json'});
    res.end(JSON.stringify({frame: state.yolo_frame_b64, dets: state.yolo_dets}));
    return;
  }

  if (pathname === '/api/ai_analyze' && req.method === 'POST') {
    const result = await handleAI();
    res.writeHead(200, {'Content-Type':'application/json'});
    res.end(JSON.stringify(result));
    return;
  }

  const ext = path.extname(pathname);
  const types = {'.html':'text/html','.js':'application/javascript',
    '.css':'text/css','.png':'image/png','.jpg':'image/jpeg','.ico':'image/x-icon'};

  if (pathname === '/' || pathname === '/index.html') {
    serveFile(res, path.join(FRONTEND, 'index.html'), 'text/html');
  } else if (ext && types[ext]) {
    serveFile(res, path.join(FRONTEND, pathname.slice(1)), types[ext]);
  } else {
    serveFile(res, path.join(FRONTEND, 'index.html'), 'text/html');
  }
});

// WebSocket upgrade
if (WS) {
  const wss = new WS.WebSocketServer({ server });
  wss.on('connection', (ws) => {
    addLog(`Browser connected (${wss.clients.size} clients)`);
    const client = {
      socket: { write: (data) => { if(ws.readyState===1) ws.send(data); }, destroy: ()=>ws.terminate() },
    };
    _wsClients.add(client);
    wsClientSend(client.socket, snapshot());
    wsClientSend(client.socket, {type:'log', entries: state._logs});
    ws.on('message', raw => handleWsMessage(raw.toString(), client.socket));
    ws.on('close',   ()  => { _wsClients.delete(client); addLog(`Browser disconnected (${wss.clients.size} remaining)`); });
  });
} else {
  server.on('upgrade', (req, socket, head) => {
    if (!wsHandshake(req, socket)) return;
    addLog(`Browser connected (${_wsClients.size+1} clients)`);
    let buf = Buffer.alloc(0);
    const client = { socket };
    _wsClients.add(client);
    wsClientSend(socket, snapshot());
    wsClientSend(socket, {type:'log', entries: state._logs});
    socket.on('data', chunk => {
      buf = Buffer.concat([buf, chunk]);
      while (true) {
        const frame = wsDecodeFrame(buf);
        if (!frame) break;
        buf = buf.slice(frame.totalLen);
        if (frame.opcode === 8) { socket.destroy(); break; }
        if (frame.opcode === 1) handleWsMessage(frame.payload.toString('utf8'), socket);
      }
    });
    socket.on('close', () => { _wsClients.delete(client); addLog(`Browser disconnected (${_wsClients.size} remaining)`); });
    socket.on('error', () => { _wsClients.delete(client); });
  });
}

// FIX 9: broadcast only re-encodes when dirty
let _lastBroadcastLogIdx = -1;
setInterval(() => {
  if (_wsClients.size === 0) return;

  wsBroadcast();

  // Only send new log entries (not the same last entry every tick)
  const logs = state._logs;
  const newStart = _lastBroadcastLogIdx + 1;
  if (newStart < logs.length) {
    const newEntries = logs.slice(newStart);
    _lastBroadcastLogIdx = logs.length - 1;
    const frame = wsEncodeText(JSON.stringify({type:'log', entries: newEntries}));
    for (const c of _wsClients) {
      try { c.socket.write(frame); } catch(_) {}
    }
  }
}, 100);

// FIX 15: YOLO watchdog — mark STALE/OFFLINE if no detections for >5s
// Without this, a crashed yolo_node.py would show stale detections forever.
setInterval(() => {
  if (!ROS2_OK) return;
  const age = Date.now() - state.yolo_last_ts;
  const prev = state.yolo_status;
  if      (age < 5000)  state.yolo_status = 'LIVE';
  else if (age < 15000) state.yolo_status = 'STALE';
  else                  state.yolo_status = 'OFFLINE';
  if (state.yolo_status !== prev) {
    _dirty = true;
    if (state.yolo_status !== 'LIVE')
      addLog(`YOLO node ${state.yolo_status} (last seen ${(age/1000).toFixed(0)}s ago)`, 'warning');
  }
}, 2000);

// ════════════════════════════════════════════════════════════════════
// MAIN
// ════════════════════════════════════════════════════════════════════
async function main() {
  console.log('='.repeat(55));
  console.log('  AMPHIBOT Mission Control — Node.js [FIXED v2]');
  console.log(`  ROS2  : ${ROS2_OK ? 'Jazzy — LIVE' : 'not found — SIM MODE'}`);
  console.log(`  Claude: ${anthropic ? 'enabled' : 'not configured'}`);
  console.log(`  sharp : ${sharp ? 'JPEG compression ON' : 'not found — install for camera feed'}`);
  console.log(`  ws pkg: ${WS ? 'yes' : 'stdlib fallback'}`);
  console.log('='.repeat(55));

  patchFrontend();

  if (ROS2_OK) {
    try { await initROS2(); }
    catch(e) { console.error('[ROS2] init failed:', e.message); ROS2_OK = false; }
  }

  if (!ROS2_OK) {
    addLog('Simulation mode active', 'warning');
    setInterval(simTick, 100);
  }

  server.listen(PORT, '0.0.0.0', () => {
    addLog(`Ready — http://localhost:${PORT}  |  ws://localhost:${PORT}`);
    console.log(`\n  Open: http://localhost:${PORT}\n`);
  });
}

main().catch(e => { console.error('Fatal:', e); process.exit(1); });