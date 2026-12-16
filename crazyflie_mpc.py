# -*- coding: utf-8 -*-
"""
file: crazyflie_mpc_casadi.py

MPC controller for Crazyflie in Webots.
- CasADi/IPOPT replaces scipy SLSQP for faster, more robust solving
- Soft 


tacle constraints (slack variables) — never infeasible
- RK4 integration of continuous dynamics
- PID low-level controller converts velocity commands to motor speeds
- GPS used as simulated Mocap feedback

Architecture:
  GPS (Mocap) --> CasADi MPC (replans every N steps) --> desired vx,vy,yaw,height
                                                               |
                                                         PID controller
                                                               |
                                                         motor commands

State:   [x, y, z, vx, vy, vz]
Control: [vx_cmd, vy_cmd, vyaw_cmd, vz_cmd]
"""

from controller import Robot
from math import cos, sin
import numpy as np
import casadi as ca
import time
import csv
from pid_controller import pid_velocity_fixed_height_controller

# ─────────────────────────────────────────────
#  MPC Parameters
# ─────────────────────────────────────────────
H        = 20       # Horizon length
N_REPLAN = 3        # Replan every N simulation steps
DT       = 0.016    # Must match basicTimeStep in .wbt
WARM_START = True
# Goal: [x, y, z, vx, vy, vz]
x_goal = np.array([2.0, 0.0, 1.05, 0.0, 0.0, 0.0])

# Cost weights
Q_pos   = 10.0      # XY position error
Q_z     = 20.0      # Z position error
Q_vel   = 8.0       # Velocity error
R_v     = 5.0       # Velocity command effort
R_yaw   = 1.0       # Yaw rate effort
P_pos   = 50.0      # Terminal XY
P_z     = 80.0      # Terminal Z
P_vel   = 5.0       # Terminal velocity

# Obstacle
obs_center  = np.array([0.0, 0.0])
half_sizes  = np.array([0.2, 0.75])
SAFE_MARGIN = 0.3
SLACK_PENALTY = 1000.0

# Control bounds
V_XY_MAX  = 0.5     # m/s
V_Z_MAX   = 0.5     # m/s
YAW_MAX   = 0.5     # rad/s


# ─────────────────────────────────────────────
#  Linearised dynamics: x_{k+1} = A*x + B*u
#  State:  [x, y, z, vx, vy, vz]
#  Input:  [vx_cmd, vy_cmd, vyaw_cmd, vz_cmd]
# ─────────────────────────────────────────────
A_np = np.eye(6)
A_np[0, 3] = DT
A_np[1, 4] = DT
A_np[2, 5] = DT

B_np = np.zeros((6, 4))
B_np[3, 0] = DT    # vx_cmd -> vx
B_np[4, 1] = DT    # vy_cmd -> vy
B_np[5, 3] = DT    # vz_cmd -> vz


# ─────────────────────────────────────────────
#  CasADi MPC class
# ─────────────────────────────────────────────
class WebotsMPC:
    """
    CasADi/IPOPT MPC for Webots Crazyflie.

    State:   x = [x, y, z, vx, vy, vz]         (6D)
    Control: u = [vx_cmd, vy_cmd, vyaw_cmd, vz_cmd]  (4D)

    Dynamics: x_{k+1} = A @ x_k + B @ u_k  (linear, velocity input)

    Obstacle: soft ellipsoidal constraint in XY plane
      ((px - cx) / (hx + margin))^2 + ((py - cy) / (hy + margin))^2 + s >= 1
      s >= 0,  penalty = SLACK_PENALTY * s
    """

    def __init__(self):
        self._prev_X = None
        self._prev_U = None
        self.solve_count = 0
        self.fail_count  = 0
        self._build()

    def _build(self):
        H   = globals()['H']
        dt  = DT
        opti = ca.Opti()

        # Decision variables
        X = opti.variable(6, H + 1)   # states
        U = opti.variable(4, H)       # controls

        # Parameters
        x0_p = opti.parameter(6)      # current state
        xg_p = opti.parameter(6)      # goal state

        # System matrices
        A = ca.DM(A_np)
        B = ca.DM(B_np)

        # ── Dynamics: Ax + Bu ──
        for k in range(H):
            opti.subject_to(X[:, k + 1] == A @ X[:, k] + B @ U[:, k])

        # Initial condition
        opti.subject_to(X[:, 0] == x0_p)

        # ── Control bounds ──
        for k in range(H):
            opti.subject_to(opti.bounded(-V_XY_MAX,  U[0, k],  V_XY_MAX))
            opti.subject_to(opti.bounded(-V_XY_MAX,  U[1, k],  V_XY_MAX))
            opti.subject_to(opti.bounded(-YAW_MAX,   U[2, k],  YAW_MAX))
            opti.subject_to(opti.bounded(-V_Z_MAX,   U[3, k],  V_Z_MAX))

        # ── Soft obstacle constraints (XY plane only) ──
        cx  = obs_center[0]
        cy  = obs_center[1]
        hx  = half_sizes[0] + SAFE_MARGIN
        hy  = half_sizes[1] + SAFE_MARGIN

        cost = 0
        slack_vars = []
        for k in range(H + 1):
            s = opti.variable()
            opti.subject_to(s >= 0)
            slack_vars.append(s)

            dx = (X[0, k] - cx) / hx
            dy = (X[1, k] - cy) / hy
            opti.subject_to(dx**2 + dy**2 + s >= 1.0)

            cost += SLACK_PENALTY * (1.0 + 0.3 * k) * s

        # ── Stage cost ──
        for k in range(H):
            # position error
            cost += Q_pos * ca.sumsqr(X[0:2, k] - xg_p[0:2])
            cost += Q_z   * (X[2, k] - xg_p[2])**2
            # velocity error
            cost += Q_vel * ca.sumsqr(X[3:6, k] - xg_p[3:6])
            # control effort
            cost += R_v   * ca.sumsqr(U[0:2, k])
            cost += R_v   * (U[3, k])**2
            cost += R_yaw * (U[2, k])**2

        # ── Terminal cost ──
        cost += P_pos * ca.sumsqr(X[0:2, H] - xg_p[0:2])
        cost += P_z   * (X[2, H] - xg_p[2])**2
        cost += P_vel * ca.sumsqr(X[3:6, H] - xg_p[3:6])

        opti.minimize(cost)

        opts = {
            'ipopt.print_level': 0,
            'print_time': 0,
            'ipopt.max_iter': 200,
            'ipopt.warm_start_init_point': 'yes',
            'ipopt.tol': 1e-4,
        }
        opti.solver('ipopt', opts)

        # Store
        self.opti      = opti
        self.X         = X
        self.U         = U
        self.x0_p      = x0_p
        self.xg_p      = xg_p
        self.slack_vars = slack_vars

    def solve(self, x0_np):
        """
        x0_np: current state [x, y, z, vx, vy, vz]
        Returns: u_first (4,) = [vx_cmd, vy_cmd, vyaw_cmd, vz_cmd]
                 solved (bool)
                 solve_ms (float)
        """
        self.solve_count += 1
        self.opti.set_value(self.x0_p, x0_np)
        self.opti.set_value(self.xg_p, x_goal)

        # Warm start
        if WARM_START and self._prev_X is not None:
            try:
                X_init = np.hstack([self._prev_X[:, 1:], self._prev_X[:, -1:]])
                U_init = np.hstack([self._prev_U[:, 1:], self._prev_U[:, -1:]])
                self.opti.set_initial(self.X, X_init)
                self.opti.set_initial(self.U, U_init)
            except Exception:
                pass
        else:
            # Cold start: linear interpolation to goal
            for k in range(H + 1):
                a = k / H
                self.opti.set_initial(self.X[0, k], x0_np[0] + a * (x_goal[0] - x0_np[0]))
                self.opti.set_initial(self.X[1, k], x0_np[1] + a * (x_goal[1] - x0_np[1]))
                self.opti.set_initial(self.X[2, k], x0_np[2] + a * (x_goal[2] - x0_np[2]))
                self.opti.set_initial(self.X[3, k], 0.0)
                self.opti.set_initial(self.X[4, k], 0.0)
                self.opti.set_initial(self.X[5, k], 0.0)

        try:
            t0  = time.time()
            sol = self.opti.solve()
            solve_ms = (time.time() - t0) * 1000

            X_sol = sol.value(self.X)
            U_sol = sol.value(self.U)
            self._prev_X = X_sol
            self._prev_U = U_sol

            u_first = U_sol[:, 0]

            total_slack = sum(sol.value(self.slack_vars[k]) for k in range(H + 1))
            if self.solve_count % 20 == 0 or total_slack > 0.01:
                print(f"[MPC] solve={solve_ms:.0f}ms "
                      f"u=[{u_first[0]:.3f},{u_first[1]:.3f},{u_first[3]:.3f}] "
                      f"slack={total_slack:.3f}")

            return u_first, True, solve_ms

        except Exception as e:
            self.fail_count += 1
            self._prev_X = None
            self._prev_U = None
            print(f"[MPC FAIL #{self.fail_count}] {str(e)[:80]}")
            return np.zeros(4), False, 0.0




def plot_results(log):

    T_START = 10.0   # <-- skip first N seconds (settle + takeoff)
    log = np.array(log)
    log = log[log[:, 0] >= T_START]  
    if len(log) == 0:
        print("No data to plot.")
        return

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Ellipse
    from scipy.signal import savgol_filter

    log   = np.array(log)
    t     = log[:, 0] - T_START
    px    = log[:, 1];  py  = log[:, 2];  pz  = log[:, 3]
    vx    = log[:, 4];  vy  = log[:, 5]
    vxd   = log[:, 7];  vyd = log[:, 8];  vzd = log[:, 9]
    dist  = log[:, 10]
    stime = log[:, 11]

    # smooth for vel/acc plots
    wl = min(11, len(t) if len(t) % 2 == 1 else len(t) - 1)
    if wl >= 5:
        px_s = savgol_filter(px, wl, 3)
        py_s = savgol_filter(py, wl, 3)
        pz_s = savgol_filter(pz, wl, 3)
    else:
        px_s, py_s, pz_s = px, py, pz

    dt_arr = np.diff(t)
    dt_arr = np.where(dt_arr < 1e-6, 1e-6, dt_arr)

    vx_fd  = np.diff(px_s) / dt_arr
    vy_fd  = np.diff(py_s) / dt_arr
    vz_fd  = np.diff(pz_s) / dt_arr
    vmag   = np.sqrt(vx_fd**2 + vy_fd**2)
    t_v    = t[:-1] 

    ax_fd  = np.diff(vx_fd) / dt_arr[:-1]
    ay_fd  = np.diff(vy_fd) / dt_arr[:-1]
    amag   = np.sqrt(ax_fd**2 + ay_fd**2)
    t_a    = t[:-2] 

    fig, axes = plt.subplots(4, 2, figsize=(15, 24))

    # ── 1. 2D map ──
    ax = axes[0, 0]
    cx, cy = obs_center
    hx, hy = half_sizes
    rect = Rectangle((cx - hx, cy - hy), 2*hx, 2*hy,
                      linewidth=2, edgecolor='red', facecolor='salmon', alpha=0.4)
    ax.add_patch(rect)
    ellipse = Ellipse((cx, cy),
                      2*(hx + SAFE_MARGIN), 2*(hy + SAFE_MARGIN),
                      linewidth=1, edgecolor='red', facecolor='none',
                      linestyle=':', alpha=0.6)
    ax.add_patch(ellipse)
    ax.plot(px, py, 'b-', linewidth=2, label='Actual path')
    ax.plot(px[0], py[0], 'go', markersize=10, label='Start')
    ax.plot(x_goal[0], x_goal[1], 'r*', markersize=16, label='Goal')
    ax.set_xlabel("X [m]");  ax.set_ylabel("Y [m]")
    ax.set_title("2D Trajectory & Obstacle")
    ax.legend(fontsize=8);  ax.grid(True, alpha=0.3);  ax.set_aspect('equal')

    # ── 2. Position over time ──
    ax = axes[0, 1]
    ax.plot(t, px, 'r-', linewidth=1.2, label='X')
    ax.plot(t, py, 'g-', linewidth=1.2, label='Y')
    ax.plot(t, pz, 'b-', linewidth=1.2, label='Z')
    ax.axhline(y=x_goal[0], color='r', linestyle='--', alpha=0.3)
    ax.axhline(y=x_goal[1], color='g', linestyle='--', alpha=0.3)
    ax.axhline(y=x_goal[2], color='b', linestyle='--', alpha=0.3)
    ax.set_xlabel("Time [s]");  ax.set_ylabel("Position [m]")
    ax.set_title("Position Over Time")
    ax.legend(fontsize=9);  ax.grid(True, alpha=0.3)

    # ── 3. Distance to goal ──
    ax = axes[1, 0]
    ax.plot(t, dist, 'k-', linewidth=1)
    ax.axhline(y=0.1, color='g', linestyle='--', alpha=0.5, label='Tolerance (0.1m)')
    ax.set_xlabel("Time [s]");  ax.set_ylabel("Distance [m]")
    ax.set_title("Distance to Goal")
    ax.legend(fontsize=8);  ax.grid(True, alpha=0.3)

    # ── 4. Solve time ──
    ax = axes[1, 1]
    ax.plot(t, stime, color='purple', linewidth=0.8)
    budget = DT * N_REPLAN * 1000
    ax.axhline(y=budget, color='r', linestyle='--',
               label=f'Budget ({budget:.0f}ms)')
    ax.set_xlabel("Time [s]");  ax.set_ylabel("Solve time [ms]")
    ax.set_title("MPC Solve Time")
    ax.legend(fontsize=8);  ax.grid(True, alpha=0.3)

    # ── 5. Velocity profile ──
    ax = axes[2, 0]
    ax.plot(t_v, vx_fd, 'r-', linewidth=1.2, label='Vx')
    ax.axhline(y= V_XY_MAX, color='gray', linestyle=':', alpha=0.6, label=f'+V_max ({V_XY_MAX})')
    ax.axhline(y=-V_XY_MAX, color='gray', linestyle=':', alpha=0.6)
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Velocity [m/s]")
    ax.set_title("Vx Profile")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # ── 6. Vy profile ──
    ax = axes[2, 1]
    ax.plot(t_v, vy_fd, 'g-', linewidth=1.2, label='Vy')
    ax.axhline(y= V_XY_MAX, color='gray', linestyle=':', alpha=0.6, label=f'+V_max ({V_XY_MAX})')
    ax.axhline(y=-V_XY_MAX, color='gray', linestyle=':', alpha=0.6)
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Velocity [m/s]")
    ax.set_title("Vy Profile")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    
    # ── 7. Ax control ──
    ax = axes[3, 0]
    ax.plot(t_a, ax_fd, 'r-', linewidth=1.2, label='Ax')
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Acceleration [m/s²]")
    ax.set_title("Control Profile — Ax")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # ── 8. Ay control ──
    ax = axes[3, 1]
    ax.plot(t_a, ay_fd, 'g-', linewidth=1.2, label='Ay')
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Acceleration [m/s²]")
    ax.set_title("Control Profile — Ay")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    png_name = "warm" if WARM_START else "cold"
    save_png = f"/home/adarsh/drone_assignment/crazyflie_project/controllers/crazyflie/webots_mpc_{png_name}.png"

    plt.savefig(save_png, dpi=150)
    print("[PLOT] Saved to webots_mpc_results.png")

# ─────────────────────────────────────────────
#  Webots setup
# ─────────────────────────────────────────────
if __name__ == '__main__':

    flight_log = []   # each row: [t, x, y, z, vx, vy, vz, vx_des, vy_des, vz_des, dist, solve_ms]
    robot    = Robot()
    timestep = int(robot.getBasicTimeStep())
    
    solve_ms_last = 0.0
    u_mpc_last    = np.zeros(4)
    # Motors
    m1 = robot.getDevice('m1_motor'); m1.setPosition(float('inf')); m1.setVelocity(-1)
    m2 = robot.getDevice('m2_motor'); m2.setPosition(float('inf')); m2.setVelocity( 1)
    m3 = robot.getDevice('m3_motor'); m3.setPosition(float('inf')); m3.setVelocity(-1)
    m4 = robot.getDevice('m4_motor'); m4.setPosition(float('inf')); m4.setVelocity( 1)

    # Sensors
    imu  = robot.getDevice('inertial_unit'); imu.enable(timestep)
    gps  = robot.getDevice('gps');           gps.enable(timestep)
    gyro = robot.getDevice('gyro');          gyro.enable(timestep)

    # PID low-level controller
    PID = pid_velocity_fixed_height_controller()

    # Build MPC (CasADi compiles on first call)
    print("[MPC] Building CasADi solver...")
    mpc = WebotsMPC()
    print("[MPC] Solver ready.")

    # State variables
    past_x     = 0.0
    past_y     = 0.0
    past_time  = 0.0
    first_step = True
    step       = 0

    # MPC output — held between replans
    vx_des     = 0.0
    vy_des     = 0.0
    yaw_des    = 0.0
    height_des = 1.0

    print("\n[MPC] Waiting 4s for physics to settle...")
    while robot.step(timestep) != -1:
        if robot.getTime() > 4.0:
            break

    past_x = gps.getValues()[0]
    past_y = gps.getValues()[1]

    print(f"[MPC] GPS stable at: ({past_x:.3f}, {past_y:.3f}, {gps.getValues()[2]:.3f})")
    print(f"[MPC] Goal: {x_goal[:3]}")
    print(f"[MPC] Obstacle: center={obs_center}, half={half_sizes}, margin={SAFE_MARGIN}")
    print(f"[MPC] H={H}, N_REPLAN={N_REPLAN}, DT={DT}\n")

    # ─────────────────────────────────────────────
    #  Main control loop
    # ─────────────────────────────────────────────
    try:
        while robot.step(timestep) != -1:

            

            t = robot.getTime()

            # ── Sensors ──
            roll     = imu.getRollPitchYaw()[0]
            pitch    = imu.getRollPitchYaw()[1]
            yaw      = imu.getRollPitchYaw()[2]
            yaw_rate = gyro.getValues()[2]
            altitude = gps.getValues()[2]
            x_global = gps.getValues()[0]
            y_global = gps.getValues()[1]

            if first_step:
                past_x     = x_global
                past_y     = y_global
                past_time  = t
                first_step = False
                continue

            dt = t - past_time
            if dt < 1e-6:
                continue

            # Sanity check
            if abs(x_global) > 6 or abs(y_global) > 6 or altitude > 5:
                past_x    = x_global
                past_y    = y_global
                past_time = t
                continue

            # Velocities
            vx_global = (x_global - past_x) / dt
            vy_global = (y_global - past_y) / dt
            cos_yaw   = cos(yaw)
            sin_yaw   = sin(yaw)
            vx_body   =  vx_global * cos_yaw + vy_global * sin_yaw
            vy_body   = -vx_global * sin_yaw + vy_global * cos_yaw

            # Full state for MPC
            x0 = np.array([x_global, y_global, altitude,
                            vx_global, vy_global, 0.0])

            # ── MPC replan ──
            if step % N_REPLAN == 0:
                u_mpc, solved, solve_ms = mpc.solve(x0)
                solve_ms_last = solve_ms        # save for logging
                u_mpc_last    = u_mpc.copy()    # save for logging
                vx_des     =  u_mpc[0]
                vy_des     =  u_mpc[1]
                yaw_des    =  u_mpc[2]
                height_des += u_mpc[3] * dt
                height_des  = np.clip(height_des, 0.2, 2.5)

                dist_to_goal = np.linalg.norm(x0[:3] - x_goal[:3])
                print(f"[t={t:.2f}s] step={step:4d} | "
                    f"pos=({x_global:.2f},{y_global:.2f},{altitude:.2f}) | "
                    f"dist={dist_to_goal:.2f}m | "
                    f"vx={vx_des:.2f} vy={vy_des:.2f} h={height_des:.2f} | "
                    f"solve={solve_ms:.0f}ms {'OK' if solved else 'FAIL'}")
                
                dist_to_goal = np.linalg.norm(x0[:3] - x_goal[:3])
                flight_log.append([
                    t,
                    x_global, y_global, altitude,
                    vx_global, vy_global, 0.0,
                    vx_des, vy_des, u_mpc[3],
                dist_to_goal, solve_ms
                ])
            
            dist_to_goal = np.linalg.norm(x0[:3] - x_goal[:3])
            if dist_to_goal < 0.1:
                print(f"[MPC] GOAL REACHED at t={t:.2f}s, dist={dist_to_goal:.3f}m")
                break
            # ── PID → motors ──
            motor_power = PID.pid(
                dt,
                vx_des, vy_des, yaw_des,
                height_des,
                roll, pitch, yaw_rate,
                altitude, vx_body, vy_body
            )

            m1.setVelocity(-motor_power[0])
            m2.setVelocity( motor_power[1])
            m3.setVelocity(-motor_power[2])
            m4.setVelocity( motor_power[3])

            past_x    = x_global
            past_y    = y_global
            past_time = t
            step     += 1

    except KeyboardInterrupt:
        print("[MPC] Ctrl+C received — saving plot...")

    finally:
            
            try:
                import csv
                log_name = "rhc_log_warm.csv" if WARM_START else "rhc_log_cold.csv"
                save_path = "/home/adarsh/drone_assignment/crazyflie_project/controllers/crazyflie/" + log_name
                with open(save_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(["step", "time_s", "solve_ms"])
                    for i, row in enumerate(flight_log):
                        writer.writerow([i, row[0], row[11]])
                print(f"[CSV] Saved {len(flight_log)} rows to {save_path}")
            except Exception as e:
                print(f"[CSV ERROR] {e}")
            try:
                plot_results(flight_log)
                print(f"[PLOT] flight_log has {len(flight_log)} rows")
            except Exception as e:
                import traceback
                print(f"[PLOT ERROR] {e}")
                traceback.print_exc()