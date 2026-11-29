import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


# FarmSimulator is a Child Class of Gymnasium so it inherits all the relevant functions from that class
class FarmSimulator(gym.Env):
    def __init__(self, num_of_paddocks, num_of_herds, animal_per_herd, area_per_paddock, episode_length, b, r, rain_thresh, over_grazing_thresh, reward_weights, one_hot = False, stretch_goal = False, growth_seed = 1):
        self.num_of_paddocks = num_of_paddocks
        self.num_of_herds = num_of_herds
        self.animal_per_herd = animal_per_herd
        self.area_per_paddock = area_per_paddock
        self.episode_length = episode_length
        self.b = b
        self.r = r
        self.rain_thresh = rain_thresh
        self.over_grazing_thresh = over_grazing_thresh
        self.reward_weights = reward_weights
        farm_rng = np.random.default_rng(growth_seed)
        self.g = farm_rng.uniform(30.0, 50.0, size=self.num_of_paddocks)
        self.one_hot = one_hot
        self.render_mode = "human"
        self.stretch_goal = stretch_goal
        if stretch_goal:
            # This is for introducing more stochasticity in the environment which would require more long term planning.
            # We model a phenomenon known as soil pugging: livestock graze on wet or saturated soil, and their hooves deform and damage the soil structure.
            self.moisture_thresh = 0.65
            self.max_soil_damage = 0.35
            # This sets the recovery days for a pugging event, as 200 > 60 its takes longer than the entire episode
            self.recovery_days = 200
            # according to literature pugging reduces utilisation of forage by approximately 37% so we model that over here
            self.pugging_utilisation_loss = 0.37
            self.soil_damage = np.zeros(self.num_of_paddocks)
        # This will be an array of size len paddocks
        self.current_forage = self.np_random.uniform(
            low=700.0, high=2600.0, size=self.num_of_paddocks
        )

        # Episode specific variables where an episode represents a full grazing season
        self.days_remaining = self.episode_length
        # so over here index i would identify which paddock each herd i is in
        self.paddock_assignment = self.np_random.integers(low=0, high=self.num_of_paddocks, size=self.num_of_herds)
        #this would be an array 
        self.raining = self.np_random.random() < self.rain_thresh

        # over here I am defining the gymnasium action and state space respectively
        self.action_space = gym.spaces.MultiDiscrete([num_of_paddocks] * num_of_herds)
        #input size corresponding to num_of_herds depends on whether it is one hot or not
        if one_hot:
            num_of_herds *= num_of_paddocks
        if self.stretch_goal:
            num_of_paddocks += 3 * num_of_paddocks
        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=np.inf,
            shape=(num_of_herds + num_of_paddocks + 2,),
            dtype=np.float32,
        )

    def update_soil_moisture(self):
        if self.raining:
            # this is sampling the rainfall intensity if its raining but only if it rains
            rainfall = self.np_random.uniform(0.5, 1.0)
        else:
            rainfall = 0.0

        # the soil moisture depends on this rainfall we have sampled
        self.soil_moisture = np.clip(
            self.soil_moisture + rainfall - self.drainage,
            0.0,
            1.0
        )

    def update_soil_damage(self, stocking_density):
        # This is modelling the recovery of the soil
        self.soil_damage = np.maximum(0.0,self.soil_damage - self.max_soil_damage / self.recovery_days)
        # so we follow a simple rule for damaging the soil in the paddocks
        # if soil moisture is greator than soil moisture thresh and animals are grazing on that particular paddock. 
        damaged_paddocks = ((self.soil_moisture > self.moisture_thresh) & (stocking_density > 0))
        # The paddocks that have been damaged have their soil damage set to the max
        self.soil_damage[damaged_paddocks] = self.max_soil_damage
        return int(damaged_paddocks.sum())


    def forage_remaining(self, starting_forage, effective_g, stocking_density):
        # This equation is taken from the following paper: Optimal grazing of a multi-paddock system using a discrete time model
        numerator = (1 - (self.r * stocking_density)/(4 * effective_g * self.b)) * starting_forage
        denominator_p1 = (1 - (self.r * stocking_density)/(4 * effective_g * self.b) - self.b * starting_forage)
        denominator_p2 =  np.exp(-(4*effective_g*self.b - self.r*stocking_density)*1) 
        return numerator / (denominator_p1 * denominator_p2 + self.b * starting_forage)

    def forage_eaten(self, starting_forage, effective_g, stocking_density, num_animals):
        # This equation is also taken from the following paper: Optimal grazing of a multi-paddock system using a discrete time model
        numerator_over_denominator = (num_animals * self.r) / (4 * effective_g * self.b**2)
        p1 = np.exp((4 * effective_g * self.b - self.r * stocking_density) * 1) - 1
        p2 = (self.b * starting_forage) / (1 - (self.r * stocking_density) / (4 * effective_g * self.b))
        return numerator_over_denominator * np.log(1 + p1 * p2)

    # overriding the parent class reset function
    # I used "*" because it was used in gymnasium's original reset function
    def reset(self, *, seed = None, options = None):
        # This resets the seed for random numbers in our environment
        super().reset(seed=seed)
        # The rest of the code resets the environment to its initial position
        self.days_remaining = self.episode_length
        self.paddock_assignment = self.np_random.integers(low=0, high=self.num_of_paddocks, size=self.num_of_herds)
        self.current_forage = self.np_random.uniform(
            low=700.0, high=2600.0, size=self.num_of_paddocks
        )
        self.raining = self.np_random.random() < self.rain_thresh
        if self.stretch_goal:
            self.soil_damage.fill(0.0)
            self.soil_moisture = np.full(self.num_of_paddocks, 0.3)
            self.drainage = self.np_random.uniform(0.15, 0.55, size=self.num_of_paddocks)
            self.update_soil_moisture()

        # I also need to make self.paddock dynamic depending on one_hot
        if self.one_hot:
            positions = np.zeros((self.num_of_herds, self.num_of_paddocks), dtype=np.float32)
            positions[np.arange(self.num_of_herds), self.paddock_assignment] = 1.0
            positions = positions.ravel()
        else:
            positions = self.paddock_assignment


        observations = np.concatenate((
            [self.days_remaining],
            positions,
            self.current_forage,
            [self.raining],
        )).astype(np.float32)

        if self.stretch_goal:
            observations = np.concatenate((
                observations,
                self.soil_moisture,
                self.soil_damage / self.max_soil_damage,
                self.drainage
            )).astype(np.float32)        
        return observations, {}


    def step(self, action):
        # action would be an array of size 'num_of herds' each index in the action array species which paddock the ith herd goes to. 
        # This action is performed at the start of the day so grazing etc takes place for that day

        # Lets start with moving all the herds to the correct places 
        old_paddocks = self.paddock_assignment.copy()
        self.paddock_assignment = action.copy()
        

        # This will be used for the distance aspect of the reward
        reward_total_distance = np.abs(self.paddock_assignment - old_paddocks).sum()
        # We also have a forage eaten reward
        reward_eaten = 0
        # We finally have an overgrazing penatly
        reward_overgrazing = 0

        # Now we need to calculate the stocking density per paddock (index i would determine stocking density of paddock i)

        # herds_per_paddocks measures how many herds assigned to each paddock
        herds_per_paddock = np.bincount(self.paddock_assignment, minlength=self.num_of_paddocks)
        animals_per_paddock = herds_per_paddock * self.animal_per_herd
        stocking_density = animals_per_paddock / self.area_per_paddock

        # changing effective g depending on rain
        effective_g = self.g.copy()
        if self.raining:
            effective_g *= 1.30 # Maybe over here this can be taken as input rather than being hardcoded

        if self.stretch_goal:
            effective_g *= (1 - self.soil_damage)

        # now we use this stocking density and the functions defined above to calculate forage remaining and forage eaten
        for i in range(self.num_of_paddocks):
            current_forage_i = self.current_forage[i]
            new_forage_i = self.forage_remaining(starting_forage=current_forage_i, effective_g=effective_g[i], stocking_density=stocking_density[i])
            if new_forage_i < self.over_grazing_thresh:
                # we need to specify a particular reward over here
                reward_overgrazing += 1
            # over here we can get forage eaten as well which contributes to our other reward
            eaten_i = self.forage_eaten(starting_forage=current_forage_i,effective_g=effective_g[i],stocking_density=stocking_density[i], num_animals=animals_per_paddock[i])
            # this is modelling less forage being eaten as a result of pugging
            if self.stretch_goal and self.soil_moisture[i] > self.moisture_thresh and stocking_density[i] > 0:
                eaten_i *= (1 - self.pugging_utilisation_loss)
            reward_eaten += eaten_i
            self.current_forage[i] = new_forage_i




        t_rewards =  - self.reward_weights[0]*reward_total_distance + self.reward_weights[1]*reward_eaten - self.reward_weights[2]*reward_overgrazing
        self.days_remaining -= 1
        terminated = False
        if self.days_remaining == 0:
            terminated = True
        self.raining = self.np_random.random() < self.rain_thresh
        pugging_events = 0
        # if we have soil damage active we compute soil damage after grazing period 
        if self.stretch_goal:
            pugging_events = self.update_soil_damage(stocking_density)
            self.update_soil_moisture()


        if self.one_hot:
            positions = np.zeros((self.num_of_herds, self.num_of_paddocks), dtype=np.float32)
            positions[np.arange(self.num_of_herds), self.paddock_assignment] = 1.0
            positions = positions.ravel()
        else:
            positions = self.paddock_assignment

        observations = np.concatenate((
            [self.days_remaining],
            positions,
            self.current_forage,
            [self.raining],
        )).astype(np.float32)


        if self.stretch_goal:
            observations = np.concatenate((
                observations,
                self.soil_moisture,
                self.soil_damage / self.max_soil_damage,
                self.drainage
            )).astype(np.float32)        

        average_soil_damage = None
        if self.stretch_goal:
            average_soil_damage = float(self.soil_damage.mean())
        else:
            average_soil_damage = 0.0





        # This info array helps with evaluations
        info = {
            "day": self.episode_length - self.days_remaining,
            "avg_forage": float(self.current_forage.mean()),
            "forage_per_paddock": self.current_forage.copy(),
            "herd_locations": self.paddock_assignment.copy(),
            "forage_eaten_kg_dm": float(reward_eaten),
            "distance_moved": int(reward_total_distance),
            "paddocks_below_threshold": int(reward_overgrazing),
            "pugging_events": pugging_events,
            "avg_soil_damage": average_soil_damage

        }
        
        return observations, t_rewards, terminated, False, info

    def render(self):
        # This clears the previous state
        plt.cla()
        plt.bar(range(self.num_of_paddocks), self.current_forage)
        herd_paddocks = self.paddock_assignment
        plt.scatter(herd_paddocks, self.current_forage[herd_paddocks] + 100, color="black")
        plt.title("Rain" if self.raining else "Dry")
        plt.pause(0.3)
        

        



        

    


    