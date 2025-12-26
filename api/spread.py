import math

C_CURRENT = 0.03
A_ADV = 0.6
B_ADV = 1.0
D0 = 50.0
K_DIFF = 5.0
PI = math.pi

def deg_to_unit_vector(deg: float):
    rad = math.radians(deg)
    return math.cos(rad), math.sin(rad)

def estimate_environment(wind_speed: float, wind_direction_deg: float):
    u_current = C_CURRENT * wind_speed
    v_adv = A_ADV * wind_speed + B_ADV * u_current
    dir_x, dir_y = deg_to_unit_vector(wind_direction_deg)
    v_adv_x = v_adv * dir_x
    v_adv_y = v_adv * dir_y
    D = max(1.0, D0 + K_DIFF * (wind_speed ** 2))
    return {
        "wind_speed": wind_speed,
        "wind_direction_deg": wind_direction_deg,
        "surface_current": u_current,
        "advection_speed": v_adv,
        "advection_vector": (v_adv_x, v_adv_y),
        "diffusivity": D
    }

def distance_front_vector(t_seconds: float, adv_vector, D: float):
    adv_x = adv_vector[0] * t_seconds
    adv_y = adv_vector[1] * t_seconds
    diff = math.sqrt(4 * D * t_seconds)
    return adv_x, adv_y, diff

def radius_from_area(area_m2: float):
    return math.sqrt(area_m2 / PI)

def estimate_spread_over_times(wind_speed: float, wind_direction_deg: float, initial_area_m2: float, times_hours=(1, 6, 24)):
    env = estimate_environment(wind_speed, wind_direction_deg)
    initial_radius = radius_from_area(initial_area_m2)
    results = []

    for h in times_hours:
        t = h * 3600
        fx, fy, diff = distance_front_vector(t, env["advection_vector"], env["diffusivity"])
        leading_radius = initial_radius + diff
        approx_area = PI * (leading_radius ** 2)
        results.append({
            "hours": h,
            "front_x_m": fx,
            "front_y_m": fy,
            "leading_radius_m": leading_radius,
            "approx_area_m2": approx_area
        })

    return {
        "env": env,
        "initial_area_m2": initial_area_m2,
        "initial_radius_m": initial_radius,
        "times": results
    }
