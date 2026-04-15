# multiAgents.py
# --------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


from game import Directions
import random, util

from game import Agent
from pacman import GameState

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState: GameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        legalMoves = gameState.getLegalActions()
        searchDepth = 2

        def expectimax(state, agentIndex, depth):
            if state.isWin() or state.isLose() or depth == 0:
                return self._scoreState(state)

            legalActions = state.getLegalActions(agentIndex)
            if not legalActions:
                return self._scoreState(state)

            nextAgent = agentIndex + 1
            nextDepth = depth
            if nextAgent == state.getNumAgents():
                nextAgent = 0
                nextDepth -= 1

            if agentIndex == 0:
                return max(
                    expectimax(state.generateSuccessor(agentIndex, action), nextAgent, nextDepth)
                    for action in legalActions
                )

            probability = 1.0 / len(legalActions)
            return sum(
                probability * expectimax(state.generateSuccessor(agentIndex, action), nextAgent, nextDepth)
                for action in legalActions
            )

        scores = []
        for action in legalMoves:
            successor = gameState.generatePacmanSuccessor(action)
            if gameState.getNumAgents() == 1:
                scores.append(self._scoreState(successor))
            else:
                scores.append(expectimax(successor, 1, searchDepth))

        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        Evaluation function for your reflex agent (question 1).

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        return self._scoreState(successorGameState, action)

    def _scoreState(self, gameState: GameState, action=None):
        newPos = gameState.getPacmanPosition()
        newFood = gameState.getFood()
        newGhostStates = gameState.getGhostStates()

        def manhattanDistance(pos1, pos2):
            return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

        if gameState.isWin():
            return float('inf')
        if gameState.isLose():
            return float('-inf')

        score = gameState.getScore()
        foodList = newFood.asList()
        capsuleList = gameState.getCapsules()

        if action == Directions.STOP:
            score -= 10

        if foodList:
            closestFood = min(manhattanDistance(newPos, food) for food in foodList)
            score += 10.0 / (closestFood + 1)
        score -= 3 * len(foodList)

        if capsuleList:
            closestCapsule = min(manhattanDistance(newPos, capsule) for capsule in capsuleList)
            score += 3.0 / (closestCapsule + 1)
        score -= 8 * len(capsuleList)

        activeGhostDistances = []
        for ghostState in newGhostStates:
            ghostPos = ghostState.getPosition()
            ghostDistance = manhattanDistance(newPos, ghostPos)

            if ghostState.scaredTimer > 0:
                score += 20.0 / (ghostDistance + 1)
            else:
                if ghostDistance == 0:
                    return float('-inf')
                activeGhostDistances.append(ghostDistance)

        if activeGhostDistances:
            closestGhost = min(activeGhostDistances)
            if closestGhost <= 1:
                return float('-inf')
            score -= 18.0 / closestGhost
            if closestGhost == 2:
                score -= 25

        return score

def scoreEvaluationFunction(currentGameState: GameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """
        def minimax(state, agentIndex, depth):
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state)

            legalActions = state.getLegalActions(agentIndex)
            if not legalActions:
                return self.evaluationFunction(state)

            nextAgent = agentIndex + 1
            nextDepth = depth
            if nextAgent == state.getNumAgents():
                nextAgent = 0
                nextDepth += 1

            values = [
                minimax(state.generateSuccessor(agentIndex, action), nextAgent, nextDepth)
                for action in legalActions
            ]

            if agentIndex == 0:
                return max(values)
            return min(values)

        bestAction = None
        bestValue = float('-inf')

        for action in gameState.getLegalActions(0):
            value = minimax(gameState.generateSuccessor(0, action), 1, 0)
            if value > bestValue:
                bestValue = value
                bestAction = action

        return bestAction

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        def alphabeta(state, agentIndex, depth, alpha, beta):
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state)

            legalActions = state.getLegalActions(agentIndex)
            if not legalActions:
                return self.evaluationFunction(state)

            nextAgent = agentIndex + 1
            nextDepth = depth
            if nextAgent == state.getNumAgents():
                nextAgent = 0
                nextDepth += 1

            if agentIndex == 0:
                value = float('-inf')
                for action in legalActions:
                    value = max(
                        value,
                        alphabeta(state.generateSuccessor(agentIndex, action), nextAgent, nextDepth, alpha, beta)
                    )
                    if value > beta:
                        return value
                    alpha = max(alpha, value)
                return value

            value = float('inf')
            for action in legalActions:
                value = min(
                    value,
                    alphabeta(state.generateSuccessor(agentIndex, action), nextAgent, nextDepth, alpha, beta)
                )
                if value < alpha:
                    return value
                beta = min(beta, value)
            return value

        alpha = float('-inf')
        beta = float('inf')
        bestAction = None
        bestValue = float('-inf')

        for action in gameState.getLegalActions(0):
            value = alphabeta(gameState.generateSuccessor(0, action), 1, 0, alpha, beta)
            if value > bestValue:
                bestValue = value
                bestAction = action
            alpha = max(alpha, bestValue)

        return bestAction

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """
        def expectimax(state, agentIndex, depth):
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state)

            legalActions = state.getLegalActions(agentIndex)
            if not legalActions:
                return self.evaluationFunction(state)

            nextAgent = agentIndex + 1
            nextDepth = depth
            if nextAgent == state.getNumAgents():
                nextAgent = 0
                nextDepth += 1

            if agentIndex == 0:
                return max(
                    expectimax(state.generateSuccessor(agentIndex, action), nextAgent, nextDepth)
                    for action in legalActions
                )

            probability = 1.0 / len(legalActions)
            return sum(
                probability * expectimax(state.generateSuccessor(agentIndex, action), nextAgent, nextDepth)
                for action in legalActions
            )

        bestAction = None
        bestValue = float('-inf')

        for action in gameState.getLegalActions(0):
            value = expectimax(gameState.generateSuccessor(0, action), 1, 0)
            if value > bestValue:
                bestValue = value
                bestAction = action

        return bestAction

def betterEvaluationFunction(currentGameState: GameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: Combines the game score with strong incentives for finishing
    food and capsules, moving toward the nearest food, chasing reachable scared
    ghosts, and keeping a healthy buffer from active ghosts.
    """
    if currentGameState.isWin():
        return float('inf')
    if currentGameState.isLose():
        return float('-inf')

    pacmanPos = currentGameState.getPacmanPosition()
    foodList = currentGameState.getFood().asList()
    capsuleList = currentGameState.getCapsules()
    ghostStates = currentGameState.getGhostStates()

    def manhattanDistance(pos1, pos2):
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    score = currentGameState.getScore()

    if foodList:
        foodDistances = [manhattanDistance(pacmanPos, food) for food in foodList]
        closestFood = min(foodDistances)
        score += 15.0 / (closestFood + 1)
        score -= 1.5 * closestFood
        score += sum(1.0 / (distance + 1) for distance in foodDistances)
    score -= 12 * len(foodList)

    if capsuleList:
        closestCapsule = min(manhattanDistance(pacmanPos, capsule) for capsule in capsuleList)
        score += 10.0 / (closestCapsule + 1)
    score -= 25 * len(capsuleList)

    activeGhostDistances = []
    scaredGhostBonus = 0

    for ghostState in ghostStates:
        ghostPos = ghostState.getPosition()
        ghostDistance = manhattanDistance(pacmanPos, ghostPos)
        scaredTime = ghostState.scaredTimer

        if scaredTime > 0:
            if ghostDistance == 0:
                scaredGhostBonus += 200
            elif scaredTime > ghostDistance:
                scaredGhostBonus += 60.0 / ghostDistance
            else:
                scaredGhostBonus += 12.0 / ghostDistance
        else:
            if ghostDistance == 0:
                return float('-inf')
            activeGhostDistances.append(ghostDistance)

    score += scaredGhostBonus

    if activeGhostDistances:
        closestGhost = min(activeGhostDistances)
        score -= 8.0 / closestGhost
        if closestGhost <= 1:
            return float('-inf')
        if closestGhost == 2:
            score -= 120
            if capsuleList:
                closestCapsule = min(manhattanDistance(pacmanPos, capsule) for capsule in capsuleList)
                score += 20.0 / (closestCapsule + 1)

    return score

# Abbreviation
better = betterEvaluationFunction
