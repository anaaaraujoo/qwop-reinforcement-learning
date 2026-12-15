from experiments.dqn import BROWSER_PATH, DRIVER_PATH
from experiments.utils import create_environment
from experiments.reward import calibrate

def main():
    env = create_environment(BROWSER_PATH, DRIVER_PATH, 1000)
    try:
        print(calibrate(env, path="reward_calibration.json"))
    finally:
        env.close()

if __name__ == "__main__":
    main()