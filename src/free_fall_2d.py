import argparse
import csv
import math 
import multiprocessing as mp
import os 
import time

def simulate_fall_2d(params):
    """
    Simulates 2d projectile motion with air drag using euler's method.
    params is a tuple of (mass, drag_coef, initial_height, v0, angle_rad, dt)
    """
    mass, drag_coef, initial_height, v0, angle_rad, dt = params
    g = 9.81

    x = 0.0
    y = initial_height
    vx = v0 * math.cos(angle_rad)
    vy = v0 * math.sin(angle_rad)
    t = 0.0

    while y > 0.0 or (t == 0.0 and vy > 0.0):
        speed = math.sqrt(vx**2 + vy**2)
        if speed > 0.0:
            drag_force = drag_coef * speed**2
            drag_acceleration = drag_force / mass
            vx -= drag_acceleration * (vx / speed) * dt
            vy -= (g + drag_acceleration * (vy / speed)) * dt
        else:
            vy -= g * dt

        x += vx * dt
        y += vy * dt
        t += dt

    final_speed = math.sqrt(vx**2 + vy**2)

    return {
        "mass": mass,
        "drag_coef": drag_coef,
        "v0": v0,
        "angle_rad": angle_rad,
        "fall_time": round(t, 4),
        "range_x": round(x, 4),
        "final_speed": round(final_speed, 4),
    }


def build_parameter_grid(
        num_masses, 
        drag_coefs=(0.01, 0.05, 0.1, 0.2), 
        v0_list=(0.0,25.0,50.0,100.0), 
        angle_rad=(0.0, math.pi/6, math.pi/4, math.pi/3), 
        initial_height=1000.0, dt=0.001
        ):
    masses = [1.0 + i * (99.0 / num_masses) for i in range(num_masses)]
    return [
        (m, d, initial_height, v0, ang, dt)
        for m in masses
        for d in drag_coefs
        for v0 in v0_list
        for ang in angle_rad
    ]


def worker(worker_id, task_slice, result_queue):
    local_results = [simulate_fall_2d(task) for task in task_slice]
    result_queue.put((worker_id, local_results))

def run_experiment(
        num_masses=5000, cores=1, output_csv="results/free_fall_2d.csv"
):
    t0 = time.perf_counter()
    tasks = build_parameter_grid(num_masses)
    t1 = time.perf_counter()

    if cores == 1:
        results = [simulate_fall_2d(task) for task in tasks]
    else:
        slices = [tasks[i::cores] for i in range(cores)]
        result_queue = mp.Queue()
        processes = []

        for i in range(cores):
            p = mp.Process(target=worker, args=(i, slices[i], result_queue))
            processes.append(p)
            p.start()

        gathered = {}
        for _ in range(cores):
            worker_id, local_results = result_queue.get()
            gathered[worker_id] = local_results

        for p in processes:
            p.join()

        results = [None] * len(tasks)
        for worker_id in range(cores):
            results[worker_id::cores] = gathered[worker_id]
    t2 = time.perf_counter()

    if output_csv:
        os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
        with open(output_csv, "w", newline="") as f:
            fieldnames = [
                "mass", 
                "drag_coef", 
                "v0", 
                "angle_rad", 
                "fall_time", 
                "range_x", 
                "final_speed"
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
    t3 = time.perf_counter()

    timings = {
        "cores": cores,
        "total_sims": len(tasks),
        "setup_time": t1 - t0,
        "compute_time": t2 - t1,
        "io_time": t3 - t2,
        "total_time": t3 - t0
    }

    return results, timings

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Parallel 2D Free-Fall and Projectile Motion Drag Simulation"
    )
    parser.add_argument("--num_masses", type=int, default=5000)
    parser.add_argument("--cores", type=int, default=1)
    parser.add_argument("--trial", type=int, default=1)
    parser.add_argument("--output_csv", type=str, default="results/free_fall_2d.csv")
    parser.add_argument("--timing-log", type=str, default="results/timings.csv")
    args = parser.parse_args()

    _, timings = run_experiment(
        num_masses=args.num_masses,
        cores=args.cores,
        output_csv=args.output_csv
    )

    os.makedirs(os.path.dirname(args.timing_log) or ".", exist_ok=True)
    file_exists = os.path.isfile(args.timing_log)
    with open(args.timing_log,"a", newline="") as f:
        fieldnames = [
            "cores",
            "trial",
            "total_sims",
            "setup_time",
            "compute_time",
            "io_time",
            "total_time"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({"trial": args.trial, **timings})