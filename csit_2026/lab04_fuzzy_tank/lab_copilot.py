import vrep
import sys
import time
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from tank import *

# --------------------------------------------------
# FUZZY CONTROLLER
# --------------------------------------------------

distance = ctrl.Antecedent(np.arange(0, 5.01, 0.01), 'distance')
velocity = ctrl.Antecedent(np.arange(0, 10.1, 0.1), 'velocity')

new_velocity = ctrl.Consequent(np.arange(0, 10.1, 0.1), 'new_velocity')

# Distance membership functions
distance['very_close'] = fuzz.trimf(distance.universe, [0, 0, 0.5])
distance['close'] = fuzz.trimf(distance.universe, [0.3, 1.0, 1.8])
distance['far'] = fuzz.trimf(distance.universe, [1.2, 3.0, 5.0])

# Velocity membership functions
velocity['slow'] = fuzz.trimf(velocity.universe, [0, 0, 4])
velocity['medium'] = fuzz.trimf(velocity.universe, [2, 5, 8])
velocity['fast'] = fuzz.trimf(velocity.universe, [6, 10, 10])

# Output membership functions
new_velocity['stop'] = fuzz.trimf(new_velocity.universe, [0, 0, 1])
new_velocity['slow'] = fuzz.trimf(new_velocity.universe, [0.5, 3, 5])
new_velocity['medium'] = fuzz.trimf(new_velocity.universe, [3, 5, 7])
new_velocity['fast'] = fuzz.trimf(new_velocity.universe, [6, 10, 10])

# Fuzzy rules
rules = [

    ctrl.Rule(distance['very_close'], new_velocity['stop']),

    ctrl.Rule(distance['close'] & velocity['fast'],
              new_velocity['slow']),

    ctrl.Rule(distance['close'] & velocity['medium'],
              new_velocity['slow']),

    ctrl.Rule(distance['close'] & velocity['slow'],
              new_velocity['slow']),

    ctrl.Rule(distance['far'] & velocity['slow'],
              new_velocity['medium']),

    ctrl.Rule(distance['far'] & velocity['medium'],
              new_velocity['fast']),

    ctrl.Rule(distance['far'] & velocity['fast'],
              new_velocity['fast'])
]

controller = ctrl.ControlSystem(rules)
simulator = ctrl.ControlSystemSimulation(controller)

# --------------------------------------------------
# CONNECTION
# --------------------------------------------------

vrep.simxFinish(-1)

clientID = vrep.simxStart(
    '127.0.0.1',
    19999,
    True,
    True,
    5000,
    5
)

if clientID == -1:
    sys.exit("Could not connect")

print("Connected")

tank = Tank(clientID)

# Front-facing sensors
sensor_names = ["EN", "NE", "NW", "WN"]
sensor_handles = []

for sensor in sensor_names:
    err, handle = vrep.simxGetObjectHandle(
        clientID,
        "Proximity_sensor_" + sensor,
        vrep.simx_opmode_blocking
    )
    sensor_handles.append(handle)

# Initialize streaming
for handle in sensor_handles:
    vrep.simxReadProximitySensor(
        clientID,
        handle,
        vrep.simx_opmode_streaming
    )

time.sleep(0.5)

# Initial speed
speed = 8.0
tank.forward(speed)

# --------------------------------------------------
# MAIN LOOP
# --------------------------------------------------

while True:

    min_distance = 5.0

    for handle in sensor_handles:

        err, detectionState, detectedPoint, \
        detectedObjectHandle, detectedSurfaceNormalVector = \
            vrep.simxReadProximitySensor(
                clientID,
                handle,
                vrep.simx_opmode_buffer
            )

        if err == 0 and detectionState:

            distance_measurement = np.linalg.norm(detectedPoint)

            if distance_measurement < min_distance:
                min_distance = distance_measurement

    simulator.input['distance'] = min_distance
    simulator.input['velocity'] = speed

    simulator.compute()

    speed = simulator.output['new_velocity']

    if speed < 0.2:
        tank.stop()
        print("Tank stopped.")
        break

    tank.forward(speed)

    print(
        "Distance: %.2f m   Speed: %.2f"
        % (min_distance, speed)
    )

    time.sleep(0.05)

vrep.simxFinish(clientID)