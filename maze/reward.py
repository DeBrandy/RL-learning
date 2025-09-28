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