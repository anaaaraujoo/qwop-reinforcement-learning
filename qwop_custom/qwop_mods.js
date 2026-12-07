// Loaded after extensions.js. Adds one message type (header 9) so Python
// can change physics parameters and read them back.
(function () {
    const H_MOD = 9;
    const G = QWOP.__i.Globals;
    const BASE_GRAVITY = G.gravity;
    const JOINTS = ["leftHip", "rightHip", "leftKnee", "rightKnee"];
    const original = WS.prototype.onmessage;

    function joint(name) {
        const j = CORE.game[name];
        if (!j || typeof j.m_maxMotorTorque !== "number") {
            throw new Error("joint not found: " + name);
        }
        return j;
    }

    function apply(msg) {
        // Read by create_player(), so these take effect at the next reset
        if ("torque" in msg) G.torqueFactor = msg.torque;
        if ("mass" in msg) G.densityFactor = msg.mass;

        // The world survives resets, so this takes effect immediately
        if ("gravity" in msg) {
            CORE.game.m_world.m_gravity.y = BASE_GRAVITY * msg.gravity;
        }

        // Immediate, lasts until the next reset rebuilds the joints
        for (const [name, factor] of Object.entries(msg.cramp || {})) {
            joint(name).m_maxMotorTorque *= factor;
        }
    }

    function state() {
        const torques = {};
        for (const name of JOINTS) torques[name] = joint(name).m_maxMotorTorque;
        // the component is a wrapper; .body is the underlying Box2D body
        const torso = CORE.game.torso._components.get("physicsBody").body;
        if (typeof torso.m_mass !== "number") {
            throw new Error("torso mass not found, fields: " + Object.keys(torso));
        }
        return {
            gravity: CORE.game.m_world.m_gravity.y,
            torso_mass: torso.m_mass,
            torques: torques,
        };
    }

    // Adds rows to the stats table; only used with stat_in_browser=True
    function show(s) {
        if (typeof CONFIG === "undefined" || !CONFIG.stat) return;
        if (!document.getElementById("cell-gravity")) {
            const row = (a, idA, b, idB) =>
                `<tr><td class="name">${a}</td><td class="value" id="${idA}"></td>` +
                `<td class="name">${b}</td><td class="value" id="${idB}"></td></tr>`;
            document.querySelector("#summary .spacer-row").insertAdjacentHTML(
                "beforebegin",
                row("Gravity:", "cell-gravity", "Torso mass:", "cell-mass") +
                row("Hips L/R:", "cell-hips", "Knees L/R:", "cell-knees"));
            // tighten the body-part table so everything still fits the window
            const style = document.createElement("style");
            style.textContent = "#metrics { height: auto !important; }" +
                "#metrics td { line-height: 14px; padding-top: 0; padding-bottom: 0; }";
            document.head.appendChild(style);
        }
        const set = (id, text) => document.getElementById(id).textContent = text;
        const t = s.torques;
        set("cell-gravity", s.gravity.toFixed(1));
        set("cell-mass", s.torso_mass.toFixed(1));
        set("cell-hips", `${t.leftHip.toFixed(0)}/${t.rightHip.toFixed(0)}`);
        set("cell-knees", `${t.leftKnee.toFixed(0)}/${t.rightKnee.toFixed(0)}`);
    }

    // Makes a cramp visible: a banner over the game and a red tint on the leg
    function mark() {
        if (typeof document === "undefined") return;
        const weak = ["left", "right"].filter((side) =>
            joint(side + "Knee").m_maxMotorTorque < 3000 * G.torqueFactor * 0.999);

        let banner = document.getElementById("cramp-banner");
        if (!banner) {
            banner = document.createElement("div");
            banner.id = "cramp-banner";
            banner.style.cssText = "position:fixed;left:12px;top:110px;z-index:10;" +
                "background:#c00;color:#fff;font:bold 18px sans-serif;" +
                "padding:6px 10px;pointer-events:none";
            document.body.appendChild(banner);
        }
        banner.style.display = weak.length ? "block" : "none";
        banner.textContent = "CRAMP: " + weak.join(" + ") + " knee";

        // reset creates new sprites, so the tint disappears by itself
        for (const side of weak) {
            for (const part of ["Calf", "Foot"]) {
                try {
                    const geometry = CORE.game[side + part].geometry;
                    const red = Object.assign(
                        Object.create(Object.getPrototypeOf(geometry.color)),
                        geometry.color);
                    red.r = 1; red.g = 0.2; red.b = 0.2;
                    geometry.set_color(red);
                } catch (e) {
                    console.log("could not tint " + side + part + ": " + e);
                }
            }
        }
    }

    WS.prototype.onmessage = function (event) {
        const bytes = new Uint8Array(event.data);
        if (bytes[0] !== H_MOD) return original.call(this, event);

        let header = H_MOD, text;
        try {
            apply(JSON.parse(new TextDecoder().decode(bytes.subarray(1))));
            const current = state();
            show(current);
            mark();
            text = JSON.stringify(current);
        } catch (e) {
            header = WS.H_ERR;
            text = String(e.stack);
        }
        const out = new TextEncoder().encode(" " + text);
        out[0] = header;
        this.ws.send(out);
    };
})();
