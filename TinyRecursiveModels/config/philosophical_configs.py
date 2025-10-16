"""
PHILOSOPHICAL TRAINING CONFIGS
Each model trained with different problem-solving strategy

Key insight: Behavioral diversity requires training diversity,
not just architectural diversity.
"""

# Model 1: LATERAL THINKER
# Strategy: Explore unexpected solutions, avoid consensus
lateral_thinker = {
    'arch': {
        'name': 'TinyRecursiveReasoningModel_ACTV1',
        'hidden_size': 256,
        'num_layers': 2,
        'min_cycles': 2,  # Allow quick insights
        'max_cycles': 8,  # But can explore deeply
        'loss': {
            'name': 'ACTLossHead',
            'ponder_epsilon': 0.02,  # Flexible halting
            'time_penalty': 0.001,   # Low penalty for thinking longer
            'diversity_bonus': 0.1   # NEW: reward being different
        }
    },
    'training': {
        'learning_rate': 3e-4,
        'temperature': 1.2,  # Higher temp during training = more exploration
        'epochs': 500
    }
}

# Model 2: DEEP ANALYZER (5 Whys)
# Strategy: Follow chains of logic deeply
deep_analyzer = {
    'arch': {
        'name': 'TinyRecursiveReasoningModel_ACTV1',
        'hidden_size': 256,
        'num_layers': 4,  # Deeper for complex reasoning
        'min_cycles': 6,  # FORCE deep thinking
        'max_cycles': 12,
        'loss': {
            'name': 'ACTLossHead',
            'ponder_epsilon': 0.01,  # Strict halting
            'time_penalty': 0.0005,  # Low penalty - encourage depth
            'consistency_bonus': 0.05  # NEW: reward stable conclusions
        }
    },
    'training': {
        'learning_rate': 2e-4,  # Slower, more careful
        'temperature': 0.8,     # More focused
        'epochs': 500,
        'data_subset': 'hard'   # Focus on complex puzzles
    }
}

# Model 3: ASSUMPTION CHALLENGER
# Strategy: Question initial conclusions, reconsider
assumption_challenger = {
    'arch': {
        'name': 'TinyRecursiveReasoningModel_ACTV1',
        'hidden_size': 256,
        'num_layers': 3,
        'min_cycles': 4,
        'max_cycles': 8,
        'loss': {
            'name': 'ACTLossHead',
            'ponder_epsilon': 0.02,
            'time_penalty': 0.001,
            'revision_bonus': 0.1  # NEW: reward changing answers
        }
    },
    'training': {
        'learning_rate': 3e-4,
        'temperature': 1.0,
        'epochs': 500,
        'data_augmentation': 'adversarial'  # Puzzles where obvious is wrong
    }
}

# Model 4: SYSTEMATIC DECOMPOSER (Divide & Conquer)
# Strategy: Break problem into parts
systematic_decomposer = {
    'arch': {
        'name': 'TinyRecursiveReasoningModel_ACTV1',
        'hidden_size': 384,  # Wider for parallel processing
        'num_layers': 2,
        'min_cycles': 3,
        'max_cycles': 6,
        'loss': {
            'name': 'ACTLossHead',
            'ponder_epsilon': 0.015,
            'time_penalty': 0.001,
            'partial_credit': True  # NEW: reward partial correctness
        }
    },
    'training': {
        'learning_rate': 3e-4,
        'temperature': 0.9,
        'epochs': 500,
        'sequential_masking': True  # NEW: solve one character at a time
    }
}

# Model 5: FAST PATTERN MATCHER
# Strategy: Quick heuristics, intuition
fast_pattern_matcher = {
    'arch': {
        'name': 'TinyRecursiveReasoningModel_ACTV1',
        'hidden_size': 128,  # Smaller, faster
        'num_layers': 2,
        'min_cycles': 2,
        'max_cycles': 4,  # FORCE quick decisions
        'loss': {
            'name': 'ACTLossHead',
            'ponder_epsilon': 0.05,  # Halt early
            'time_penalty': 0.005,   # High penalty for overthinking
            'confidence_bonus': 0.05  # NEW: reward decisive answers
        }
    },
    'training': {
        'learning_rate': 4e-4,  # Faster learning
        'temperature': 0.7,     # More confident/decisive
        'epochs': 500,
        'data_subset': 'easy'   # Focus on pattern-matchable puzzles
    }
}
