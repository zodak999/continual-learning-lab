import random
import torch
import torch.nn as nn
import torch.optim as optim

# Fix randomness so we can compare improvements fairly later
random.seed(42)
torch.manual_seed(42)


# 1. THE INTERACTIVE WORLD (5x5 Grid, 4 Rooms)
class FourRoomsEnv:
    GOALS = [(4, 4), (0, 0), (0, 4), (4, 0)]  # Corner goals for Rooms 0-3

    def reset(self, room_id, start_pos=None):
        self.room = room_id
        self.gx, self.gy = self.GOALS[room_id]
        if start_pos is None:
            while True:
                self.x = random.randint(0, 4)
                self.y = random.randint(0, 4)
                if (self.x, self.y) != (self.gx, self.gy):
                    break
        else:
            self.x, self.y = start_pos
        self.steps = 0
        return self._state()

    def _state(self):
        # What the agent "sees": [x, y, is_room0, is_room1, is_room2, is_room3]
        room_id_vec = [1.0 if i == self.room else 0.0 for i in range(4)]
        return [self.x / 4.0, self.y / 4.0] + room_id_vec

    def step(self, action):
        old_dist = abs(self.x - self.gx) + abs(self.y - self.gy)
        nx, ny = self.x, self.y

        if action == 0: ny = min(4, ny + 1)    # Up
        elif action == 1: ny = max(0, ny - 1)  # Down
        elif action == 2: nx = max(0, nx - 1)  # Left
        elif action == 3: nx = min(4, nx + 1)  # Right

        self.x, self.y = nx, ny
        self.steps += 1
        new_dist = abs(self.x - self.gx) + abs(self.y - self.gy)

        # Reward: +5 for reaching the treasure, +0.2 closer, -0.3 farther/wall
        if (self.x, self.y) == (self.gx, self.gy):
            return self._state(), 5.0, True, False

        reward = 0.2 if new_dist < old_dist else -0.3
        timeout = self.steps >= 15
        return self._state(), reward, False, timeout


# 2. THE AGENT'S BRAIN (Takes 6 inputs -> predicts score for each of 4 moves)
def make_brain():
    return nn.Sequential(
        nn.Linear(6, 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, 4),
    )


# 3. EXAM (Test the agent from all 24 starting squares in a room)
def evaluate(net, env, room_id):
    net.eval()
    gx, gy = env.GOALS[room_id]
    wins = 0
    with torch.no_grad():
        for x in range(5):
            for y in range(5):
                if (x, y) == (gx, gy):
                    continue
                state = env.reset(room_id, start_pos=(x, y))
                for _ in range(12):
                    q_vals = net(torch.tensor(state, dtype=torch.float32))
                    action = int(torch.argmax(q_vals).item())
                    state, _, reached_goal, _ = env.step(action)
                    if reached_goal:
                        wins += 1
                        break
    return (wins / 24.0) * 100.0


# 4. LEARNING LOOP (Standard Q-Learning on ONE room at a time)
def train_room(net, target_net, optimizer, env, room_id, episodes=250):
    net.train()
    buffer = []  # Short-term memory for ONLY the current room
    total_steps = 0

    for ep in range(episodes):
        state = env.reset(room_id)
        eps = max(0.1, 1.0 - ep / 180.0)  # Explore a lot early, then exploit
        done = False

        while not done:
            # SEE -> ACT
            if random.random() < eps:
                action = random.randint(0, 3)
            else:
                with torch.no_grad():
                    q_vals = net(torch.tensor(state, dtype=torch.float32))
                    action = int(torch.argmax(q_vals).item())

            # WORLD REACTS -> FEEDBACK (REWARD)
            next_state, reward, reached_goal, timeout = env.step(action)
            done = reached_goal or timeout

            buffer.append((state, action, reward, next_state, float(reached_goal)))
            if len(buffer) > 2000:
                buffer.pop(0)

            state = next_state
            total_steps += 1

            # Update weights from a random batch of 32 past steps
            if len(buffer) >= 64 and total_steps % 2 == 0:
                batch = random.sample(buffer, 32)
                s, a, r, ns, g = zip(*batch)

                s_t = torch.tensor(s, dtype=torch.float32)
                a_t = torch.tensor(a, dtype=torch.long).unsqueeze(1)
                r_t = torch.tensor(r, dtype=torch.float32)
                ns_t = torch.tensor(ns, dtype=torch.float32)
                g_t = torch.tensor(g, dtype=torch.float32)

                # Current guess vs. Reality (reward + best future move)
                q_pred = net(s_t).gather(1, a_t).squeeze(1)
                with torch.no_grad():
                    q_next = target_net(ns_t).max(1).values
                    q_target = r_t + 0.9 * q_next * (1.0 - g_t)

                loss = nn.functional.mse_loss(q_pred, q_target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if total_steps % 50 == 0:
                target_net.load_state_dict(net.state_dict())

    target_net.load_state_dict(net.state_dict())


# 5. RUN THE SEQUENTIAL TEST (Room 0 -> Room 1 -> Room 2 -> Room 3)
env = FourRoomsEnv()
brain = make_brain()
target_brain = make_brain()
target_brain.load_state_dict(brain.state_dict())
optimizer = optim.Adam(brain.parameters(), lr=1e-3)

scores = []

print("Training sequentially on 4 rooms (NO continual learning yet)...\n")
for room in range(4):
    train_room(brain, target_brain, optimizer, env, room)
    row = [evaluate(brain, env, r) for r in range(4)]
    scores.append(row)
    formatted = " | ".join(f"Room {r}: {row[r]:5.1f}%" for r in range(4))
    print(f"After Room {room} -> {formatted}")

# Backward Transfer (BWT): how much earlier rooms dropped by the end
bwt = sum(scores[3][i] - scores[i][i] for i in range(3)) / 3.0
final_avg = sum(scores[3]) / 4.0

print(f"\nFinal Average Accuracy: {final_avg:.1f}%")
print(f"Backward Transfer (BWT): {bwt:+.1f}%  (strongly negative = catastrophic forgetting)")