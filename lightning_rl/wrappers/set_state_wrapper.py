from pettingzoo.utils.env import AECEnv
from pettingzoo.utils.wrappers import BaseWrapper
from collections import Counter

class SetStateWrapper(BaseWrapper):
    def __init__(self, env: AECEnv):
        if not env.metadata["name"] == "connect_four_v3":
            raise NotImplementedError("StaticOpponentWrapper only works with connect_four_v3")
        super().__init__(env)

    def set_state(self, board: list[list[int]])->None:
        flat_board = [item for row in board for item in row]
        counter = Counter(flat_board)
        
        self.env.unwrapped.board = flat_board
        obs, _, _, _, info = self.env.last()
        
        # TerminateIllegalWrapper needs these to be set
        self.env._prev_obs = obs
        self.env._prev_info = info
        
        # set the correct player turn
        if counter[1] > counter[2]:
            if self.env.unwrapped.agent_selection == "player_0":
                self.env.unwrapped.agent_selection = self.env.unwrapped._agent_selector.next()


if __name__ == "__main__":
    from pettingzoo.classic.connect_four_v3 import env as connect_four
    env = SetStateWrapper(connect_four(render_mode="human"))
    env.reset(seed=123)
    board = [
        [0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0],
        [1,0,0,1,2,0,0],
    ]
    env.set_state(board)
    terminated, truncated = False, False
    while not (terminated or truncated):
        env.render()
        action = int(input("Enter action: "))
        env.step(action)
        _, reward, terminated, truncated, _ = env.last()