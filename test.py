import gymnasium as gym
import qwop_gym
import time
from pathlib import Path
from multiprocessing import freeze_support

def main():
    browser_path = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    driver_path = Path(r"C:\Users\franc\.cache\selenium\chromedriver\win64\158.0.8127.91\chromedriver.exe")
    env = gym.make("QWOP-v1", render_mode="human", browser=str(browser_path), driver=str(driver_path))

    try:
        observation, info = env.reset()
        print("QWOP launched!")
        print("Action space:", env.action_space)

        for step in range(500):
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            print(f"Step: {step + 1}, Action: {action}, Reward: {reward}")
            if terminated or truncated:
                print("Episode finished!")
                break
            time.sleep(0.05)
    finally:
        env.close()

if __name__ == "__main__":
    freeze_support()
    main()