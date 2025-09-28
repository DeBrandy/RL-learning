import random
from maze import MazeEnv
import numpy as np
# 创建环境
env = MazeEnv()

# 初始化 Q 表
state_space_size = env.maze_size
action_space_size = env.action_space.n
Q_table = np.zeros((state_space_size[0], state_space_size[1], action_space_size))

# 超参数
num_episodes = 2000
max_steps_per_episode = 100

learning_rate = 0.1  # 学习率
discount_rate = 0.99  # 折扣因子

exploration_rate = 1  # 初始探索率
max_exploration_rate = 1
min_exploration_rate = 0.01
exploration_decay_rate = 0.005

# 记录所有回合的奖励
rewards_all_episodes = []

# Q 学习算法
for episode in range(num_episodes):
    state = env.reset()
    done = False
    rewards_current_episode = 0
    
    for step in range(max_steps_per_episode):
        
        # 探索-利用策略
        exploration_rate_threshold = random.uniform(0, 1)
        if exploration_rate_threshold > exploration_rate:
            # 选择具有最高 Q 值的动作（利用）
            actions = Q_table[state[0], state[1], :]
            action = np.argmax(actions)
        else:
            # 随机选择动作（探索）
            action = env.action_space.sample()
        
        # 执行动作
        new_state, reward, done, info = env.step(action)
        
        # 更新 Q 表
        old_value = Q_table[state[0], state[1], action]
        next_max = np.max(Q_table[new_state[0], new_state[1], :])
        
        new_value = (1 - learning_rate) * old_value + learning_rate * (reward + discount_rate * next_max)
        Q_table[state[0], state[1], action] = new_value
        
        state = new_state
        rewards_current_episode += reward
        
        if done:
            break
    
    # 探索率衰减
    exploration_rate = min_exploration_rate + \
        (max_exploration_rate - min_exploration_rate) * np.exp(-exploration_decay_rate * episode)
    
    rewards_all_episodes.append(rewards_current_episode)

# 打印训练结束信息
print("训练结束。\n")





# test
import time
from IPython.display import clear_output

for episode in range(3):
    state = env.reset()
    done = False
    print(f"回合 {episode+1}\n\n")
    time.sleep(1)
    
    for step in range(max_steps_per_episode):
        clear_output(wait=True)
        env.render()
        time.sleep(1)
        
        # 选择具有最高 Q 值的动作
        actions = Q_table[state[0], state[1], :]
        action = np.argmax(actions)
        
        new_state, reward, done, info = env.step(action)
        
        state = new_state

        if done:
            clear_output(wait=True)
            env.render()
            if reward == 10:
                print("成功到达终点！")
            else:
                print("未能到达终点。")
            time.sleep(3)
            break
print("测试结束。")





# reward曲线
import matplotlib.pyplot as plt

# 计算每一百个回合的平均奖励
rewards_per_hundred_episodes = np.split(np.array(rewards_all_episodes), num_episodes/100)

count = 100
print("********每一百个回合的平均奖励********\n")
for r in rewards_per_hundred_episodes:
    print(f"回合 {count}: 平均奖励：{sum(r)/100}")
    count += 100

# 绘制奖励曲线
plt.plot(rewards_all_episodes)
plt.xlabel('回合')
plt.ylabel('奖励')
plt.title('奖励随回合的变化')
plt.show()