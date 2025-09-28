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