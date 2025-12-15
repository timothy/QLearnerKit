import Foundation
import MLX
import MLXRandom

/// Q-Learning with Dyna-Q Implementation
///
/// A tabular Q-learning agent with optional Dyna-Q planning for improved sample efficiency.
/// Designed for discrete state/action environments.
///
/// Usage:
/// ```swift
/// let learner = QLearner(numStates: 100, numActions: 4, dyna: 200)
///
/// // Initialize with starting state
/// var action = learner.querysetstate(initialState)
///
/// // Main learning loop
/// while !done {
///     let nextState = environment.step(action)
///     let reward = environment.getReward(nextState)
///     action = learner.query(nextState, reward: reward)
/// }
/// ```
///
/// Example - Grid World:
/// - State encoding: row * numCols + col (e.g., 10x10 grid = 100 states)
/// - Actions: 0=North, 1=East, 2=South, 3=West
/// - Rewards: -1 per step, +1 at goal, -100 for obstacles
public class QLearner {
    
    private let numStates: Int
    private let numActions: Int
    private let alpha: Float
    private let gamma: Float
    private var rar: Float
    private let radr: Float
    private let dyna: Int
    private let verbose: Bool
    
    /// Q-table: expected value of (state, action) pairs
    private var Q: MLXArray
    
    /// Dyna model components (only used if dyna > 0)
    /// T[s,a] = resulting state s' (deterministic model)
    /// R[s,a] = observed reward
    /// visited tracks which (s,a) pairs have been experienced
    private var T: MLXArray
    private var R: MLXArray
    private var visited: [[Bool]]
    
    /// Current state and action (for experience tuple tracking)
    private var s: Int = 0
    private var a: Int = 0
    
    /// Tabular Q-Learning agent with optional Dyna-Q model-based planning
    /// - Parameters:
    ///   - numStates: Size of discrete state space
    ///   - numActions: Number of available actions
    ///   - alpha: Learning rate [0.0-1.0], controls update step size
    ///   - gamma: Discount factor [0.0-1.0], weights future vs immediate rewards
    ///   - rar: Random action rate (epsilon), probability of exploration
    ///   - radr: Decay rate for rar after each update (rar *= radr)
    ///   - dyna: Number of simulated planning steps per real experience (0 = disabled)
    ///   - verbose: Enable debug printing
    public init(
        numStates: Int = 100,
        numActions: Int = 4,
        alpha: Float = 0.2,
        gamma: Float = 0.9,
        rar: Float = 0.5,
        radr: Float = 0.99,
        dyna: Int = 0,
        verbose: Bool = false
    ) {
        self.numStates = numStates
        self.numActions = numActions
        self.alpha = alpha
        self.gamma = gamma
        self.rar = rar
        self.radr = radr
        self.dyna = dyna
        self.verbose = verbose
        
        self.Q = MLXArray.zeros([numStates, numActions])
        self.T = MLXArray.zeros([numStates, numActions], dtype: .int32)
        self.R = MLXArray.zeros([numStates, numActions])
        self.visited = Array(repeating: Array(repeating: false, count: numActions), count: numStates)
        
        if verbose {
            print("QLearner initialized: states=\(numStates), actions=\(numActions), alpha=\(alpha), gamma=\(gamma), rar=\(rar), radr=\(radr), dyna=\(dyna)")
        }
    }
    
    /// Set current state and select action WITHOUT updating Q-table
    ///
    /// Use this to initialize the agent at the start of an episode or
    /// when resetting to a new state without learning from a transition.
    ///
    /// - Parameter s: The state to set (e.g., starting position)
    /// - Returns: Selected action (may be random based on rar)
    public func querysetstate(_ s: Int) -> Int {
        self.s = s
        self.a = selectAction(s)
        
        if verbose {
            print("querysetstate: s=\(s), a=\(a)")
        }
        
        return a
    }
    
    /// Process experience tuple (s, a, s', r) and select next action
    ///
    /// This is the main learning method. It:
    /// 1. Updates Q-table using the observed transition
    /// 2. Runs Dyna planning steps if enabled
    /// 3. Decays exploration rate
    /// 4. Selects and returns the next action
    ///
    /// - Parameters:
    ///   - sPrime: New state after taking action self.a from state self.s
    ///   - reward: Immediate reward received for this transition
    /// - Returns: Next action to take from sPrime
    public func query(_ sPrime: Int, reward: Float) -> Int {
        updateQ(s: s, a: a, sPrime: sPrime, r: reward)
        
        if dyna > 0 {
            updateDynaModel(s: s, a: a, sPrime: sPrime, r: reward)
            dynaPlanning()
        }
        
        rar *= radr
        
        let aPrime = selectAction(sPrime)
        
        if verbose {
            print("query: s=\(s), a=\(a), s'=\(sPrime), r=\(reward), a'=\(aPrime)")
        }
        
        s = sPrime
        a = aPrime
        
        return aPrime
    }
    
    /// Apply Bellman update to Q-table
    ///
    /// Q(s,a) ← Q(s,a) + α[r + γ·max_a'(Q(s',a')) - Q(s,a)]
    private func updateQ(s: Int, a: Int, sPrime: Int, r: Float) {
        let currentQ = Q[s, a].item(Float.self)
        let bestFutureQ = max(Q[sPrime]).item(Float.self)
        let tdTarget = r + gamma * bestFutureQ
        let tdError = tdTarget - currentQ
        
        Q[s, a] = MLXArray(currentQ + alpha * tdError)
    }
    
    /// Epsilon-greedy action selection
    ///
    /// Returns random action with probability rar (exploration),
    /// otherwise returns action with highest Q-value (exploitation).
    private func selectAction(_ s: Int) -> Int {
        if Float.random(in: 0..<1) < rar {
            return Int.random(in: 0..<numActions)
        }
        return argmax(Q[s])
    }
    
    /// Update Dyna's environment model with observed transition
    ///
    /// Stores deterministic transition: model(s,a) → (s', r)
    private func updateDynaModel(s: Int, a: Int, sPrime: Int, r: Float) {
        T[s, a] = MLXArray(Int32(sPrime))
        R[s, a] = MLXArray(r)
        visited[s][a] = true
    }
    
    /// Perform Dyna-Q planning: simulate experiences from model
    ///
    /// Randomly samples from previously visited (s,a) pairs and
    /// performs Q-updates using the learned model predictions.
    private func dynaPlanning() {
        var visitedPairs: [(s: Int, a: Int)] = []
        for s in 0..<numStates {
            for a in 0..<numActions {
                if visited[s][a] {
                    visitedPairs.append((s, a))
                }
            }
        }
        
        guard !visitedPairs.isEmpty else { return }
        
        for _ in 0..<dyna {
            let pair = visitedPairs.randomElement()!
            let sPrime = T[pair.s, pair.a].item(Int32.self)
            let r = R[pair.s, pair.a].item(Float.self)
            
            updateQ(s: pair.s, a: pair.a, sPrime: Int(sPrime), r: r)
        }
    }
    
    private func argmax(_ array: MLXArray) -> Int {
        let values = array.asArray(Float.self)
        guard let maxIndex = values.enumerated().max(by: { $0.element < $1.element })?.offset else {
            return 0
        }
        return maxIndex
    }
    
    /// Extract greedy policy from Q-table
    /// - Returns: Array of shape (numStates,) with best action for each state
    public func getPolicy() -> [Int] {
        var policy: [Int] = []
        for s in 0..<numStates {
            policy.append(argmax(Q[s]))
        }
        return policy
    }
    
    /// Return copy of Q-table for inspection
    public func getQTable() -> MLXArray {
        return Q
    }
}
