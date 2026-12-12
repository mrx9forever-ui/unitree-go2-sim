import * as THREE from 'three';

const FREE_JOINT = 0; // mjJNT_FREE

/**
 * Runs a pretrained RL locomotion policy (ONNX) or PD/Zero-Torque fallback
 * against a compiled MuJoCo model.
 */
export class PolicyController {
  constructor(mujoco, model, data, config) {
    this.mujoco = mujoco;
    this.model = model;
    this.data = data;
    this.cfg = config;

    this.ort = null;
    this.session = null;
    this.inputName = null;
    this.outputName = null;
    this.busy = false;
    this.ready = false;

    // 'onnx' | 'pd' | 'ragdoll'
    this.mode = 'onnx';

    this.n = config.jointOrder.length;
    this.action = new Float32Array(this.n);
    this.command = new Float32Array(3); // [vx, vy, yawRate]

    this._q = new THREE.Quaternion();
    this._qInv = new THREE.Quaternion();
    this._v = new THREE.Vector3();

    this._buildIndexMaps();
    this._buildGains();
    this._buildObsLayout();
  }

  _buildIndexMaps() {
    const { mujoco, model, cfg } = this;
    const JOINT = mujoco.mjtObj.mjOBJ_JOINT.value;

    this.qposAdr = new Int32Array(this.n);
    this.dofAdr = new Int32Array(this.n);
    this.actId = new Int32Array(this.n);
    this.defaultPos = new Float32Array(this.n);

    for (let i = 0; i < this.n; i++) {
      const name = cfg.jointOrder[i];
      const jid = mujoco.mj_name2id(model, JOINT, name);
      if (jid < 0) throw new Error(`Joint not found in model: "${name}"`);

      this.qposAdr[i] = model.jnt_qposadr[jid];
      this.dofAdr[i] = model.jnt_dofadr[jid];

      let aid = -1;
      for (let a = 0; a < model.nu; a++) {
        if (model.actuator_trnid[a * 2] === jid) {
          aid = a;
          break;
        }
      }
      if (aid < 0) throw new Error(`No actuator controls joint "${name}"`);
      this.actId[i] = aid;

      const d = cfg.defaultJointAngles[name];
      this.defaultPos[i] = d === undefined ? 0 : d;
    }

    this.freeQposAdr = 0;
    this.freeDofAdr = 0;
    for (let j = 0; j < model.njnt; j++) {
      if (model.jnt_type[j] === FREE_JOINT) {
        this.freeQposAdr = model.jnt_qposadr[j];
        this.freeDofAdr = model.jnt_dofadr[j];
        break;
      }
    }
  }

  _buildGains() {
    const { model, cfg } = this;
    const n = this.n;

    this.kp = new Float32Array(n);
    this.kd = new Float32Array(n);
    this.ctrlRange = new Float32Array(n);

    const ctrlrange = model.actuator_ctrlrange;
    for (let i = 0; i < n; i++) {
      const name = cfg.jointOrder[i];
      const g = cfg.jointGains ? cfg.jointGains[name] : undefined;
      this.kp[i] = g?.kp ?? (Array.isArray(cfg.kp) ? cfg.kp[i] : cfg.kp ?? 20);
      this.kd[i] = g?.kd ?? (Array.isArray(cfg.kd) ? cfg.kd[i] : cfg.kd ?? 0.5);

      let lim = Infinity;
      if (ctrlrange) {
        const a = this.actId[i];
        const lo = ctrlrange[a * 2];
        const hi = ctrlrange[a * 2 + 1];
        if (hi > lo) lim = Math.max(Math.abs(lo), Math.abs(hi));
      }
      this.ctrlRange[i] = lim;
    }
  }

  _buildObsLayout() {
    const { cfg } = this;
    const n = this.n;
    const s = cfg.obsScales;

    const dims = {
      angVel: 3,
      linVel: 3,
      gravity: 3,
      command: 3,
      dofPos: n,
      dofVel: n,
      actions: n,
    };

    this.segments = cfg.obsOrder.map((name) => {
      if (!(name in dims)) throw new Error(`Unknown observation segment: "${name}"`);
      return { name, dim: dims[name] };
    });

    this.obsDim = this.segments.reduce((acc, seg) => acc + seg.dim, 0);
    this.obs = new Float32Array(this.obsDim);
    this._scales = s;
  }

  async load(source, externalData) {
    const ort = await import('onnxruntime-web/wasm');
    ort.env.wasm.numThreads = 1;

    const options = {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    };
    if (externalData && externalData.length) options.externalData = externalData;

    this.session = await ort.InferenceSession.create(source, options);
    this.ort = ort;
    this.inputName = this.session.inputNames[0];
    this.outputName = this.session.outputNames[0];
    this.ready = true;
    return this;
  }

  attachSession(ort, session) {
    this.ort = ort;
    this.session = session;
    this.inputName = session.inputNames[0];
    this.outputName = session.outputNames[0];
    this.ready = true;
    return this;
  }

  setMode(mode) {
    this.mode = mode;
    if (mode !== 'onnx') {
      this.action.fill(0);
    }
  }

  reset() {
    this.action.fill(0);
    this.command.fill(0);
  }

  setCommand(vx, vy, yawRate) {
    this.command[0] = vx;
    this.command[1] = vy;
    this.command[2] = yawRate;
  }

  /** Apply an instantaneous velocity kick to the torso to test RL balance recovery. */
  applyImpulse(dvx, dvy, dvz = 0) {
    const fd = this.freeDofAdr;
    this.data.qvel[fd] += dvx;
    this.data.qvel[fd + 1] += dvy;
    this.data.qvel[fd + 2] += dvz;
  }

  /** Read basic telemetry for HUD display. */
  getTelemetry() {
    const fq = this.freeQposAdr;
    const fd = this.freeDofAdr;
    const q = this.data.qpos;
    const qv = this.data.qvel;

    const speed = Math.hypot(qv[fd], qv[fd + 1]);
    const height = q[fq + 2];

    // Roll & pitch from base quaternion (w, x, y, z)
    this._q.set(q[fq + 4], q[fq + 5], q[fq + 6], q[fq + 3]);
    this._v.set(0, 0, 1).applyQuaternion(this._q);
    const tiltDeg = Math.acos(Math.max(-1, Math.min(1, this._v.z))) * (180 / Math.PI);

    return {
      x: q[fq],
      y: q[fq + 1],
      z: height,
      speed,
      tiltDeg,
    };
  }

  buildObs() {
    const { data, cfg } = this;
    const q = data.qpos;
    const qv = data.qvel;
    const n = this.n;
    const obs = this.obs;
    let o = 0;

    const fq = this.freeQposAdr;
    this._q.set(q[fq + 4], q[fq + 5], q[fq + 6], q[fq + 3]);
    this._qInv.copy(this._q).invert();

    this._v.set(0, 0, -1).applyQuaternion(this._qInv);
    const gx = this._v.x;
    const gy = this._v.y;
    const gz = this._v.z;

    const fd = this.freeDofAdr;
    const wx = qv[fd + 3];
    const wy = qv[fd + 4];
    const wz = qv[fd + 5];

    this._v.set(qv[fd], qv[fd + 1], qv[fd + 2]).applyQuaternion(this._qInv);
    const lx = this._v.x;
    const ly = this._v.y;
    const lz = this._v.z;

    for (const seg of this.segments) {
      switch (seg.name) {
        case 'angVel': {
          const k = this._scales.angVel;
          obs[o++] = wx * k;
          obs[o++] = wy * k;
          obs[o++] = wz * k;
          break;
        }
        case 'linVel': {
          const k = this._scales.linVel;
          obs[o++] = lx * k;
          obs[o++] = ly * k;
          obs[o++] = lz * k;
          break;
        }
        case 'gravity':
          obs[o++] = gx;
          obs[o++] = gy;
          obs[o++] = gz;
          break;
        case 'command':
          obs[o++] = this.command[0] * cfg.commandScales.linVel;
          obs[o++] = this.command[1] * cfg.commandScales.linVel;
          obs[o++] = this.command[2] * cfg.commandScales.angVel;
          break;
        case 'dofPos': {
          const k = this._scales.dofPos;
          for (let i = 0; i < n; i++) {
            obs[o++] = (q[this.qposAdr[i]] - this.defaultPos[i]) * k;
          }
          break;
        }
        case 'dofVel': {
          const k = this._scales.dofVel;
          for (let i = 0; i < n; i++) obs[o++] = qv[this.dofAdr[i]] * k;
          break;
        }
        case 'actions':
          for (let i = 0; i < n; i++) obs[o++] = this.action[i];
          break;
      }
    }

    return obs;
  }

  apply() {
    const { data, cfg } = this;

    if (this.mode === 'ragdoll') {
      for (let i = 0; i < this.n; i++) {
        data.ctrl[this.actId[i]] = 0;
      }
      return;
    }

    const clip = cfg.clipActions ?? 100;
    const torqueMode = cfg.controlMode === 'torque';

    for (let i = 0; i < this.n; i++) {
      const a = this.mode === 'onnx' && this.ready
        ? Math.max(-clip, Math.min(clip, this.action[i]))
        : 0;
      let u;

      if (torqueMode && this.mode === 'onnx' && this.ready) {
        u = a * cfg.actionScale;
      } else {
        const target = this.defaultPos[i] + a * cfg.actionScale;
        const q = data.qpos[this.qposAdr[i]];
        const qd = data.qvel[this.dofAdr[i]];
        u = this.kp[i] * (target - q) - this.kd[i] * qd;
      }

      const lim = this.ctrlRange[i];
      data.ctrl[this.actId[i]] = Math.max(-lim, Math.min(lim, u));
    }
  }

  async tick() {
    if (this.mode !== 'onnx' || !this.ready || this.busy) return;
    this.busy = true;
    try {
      const obs = this.buildObs();
      const tensor = new this.ort.Tensor('float32', obs, [1, this.obsDim]);
      const out = await this.session.run({ [this.inputName]: tensor });
      const data = out[this.outputName].data;
      for (let i = 0; i < this.n; i++) this.action[i] = data[i];
    } catch (e) {
      console.error('ONNX policy inference failed:', e);
      this.ready = false;
    } finally {
      this.busy = false;
    }
  }
}
