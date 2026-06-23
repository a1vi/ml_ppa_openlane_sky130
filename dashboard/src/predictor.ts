export interface TreeNode {
  isLeaf: boolean;
  value?: number;
  feature?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

export interface Model {
  trees: TreeNode[];
}

export interface TargetStats {
  mean: number;
  min: number;
  max: number;
}

export interface DesignStats {
  total_runs: number;
  pass_runs: number;
  pass_rate: number;
  clock_period_range: [number, number];
  core_util_range: [number, number];
  density_range: [number, number];
  core_area_um2?: TargetStats;
  cell_count?: TargetStats;
  wns?: TargetStats;
  power_total_uW?: TargetStats;
}

export interface ModelsData {
  feature_names: string[];
  designs: string[];
  classifier: Model;
  regressors: { [target: string]: Model };
  stats: { [design: string]: DesignStats };
}

export function evaluateTree(node: TreeNode, features: number[]): number {
  if (node.isLeaf) {
    return node.value ?? 0;
  }
  const featIndex = node.feature!;
  const threshold = node.threshold!;
  const featVal = features[featIndex] ?? 0;
  if (featVal <= threshold) {
    return evaluateTree(node.left!, features);
  } else {
    return evaluateTree(node.right!, features);
  }
}

export function evaluateForest(forest: Model, features: number[]): number {
  if (!forest.trees || forest.trees.length === 0) return 0;
  let sum = 0;
  for (const tree of forest.trees) {
    sum += evaluateTree(tree, features);
  }
  return sum / forest.trees.length;
}

export function predictPPA(
  models: ModelsData,
  inputs: {
    design: string;
    clock_period: number;
    freq_mhz: number;
    core_util: number;
    density: number;
    synth_strategy: number;
  }
) {
  const features: number[] = [];
  
  // OHE mapping
  const inputMap: { [key: string]: number } = {
    clock_period: inputs.clock_period,
    freq_mhz: inputs.freq_mhz,
    core_util: inputs.core_util,
    density: inputs.density,
    synth_strategy: inputs.synth_strategy,
  };
  
  // Set design OHE
  models.designs.forEach(d => {
    inputMap[`design_${d}`] = inputs.design.toLowerCase() === d.toLowerCase() ? 1 : 0;
  });
  
  models.feature_names.forEach(name => {
    features.push(inputMap[name] ?? 0);
  });
  
  // Predict feasibility (pass probability)
  const passProbability = evaluateForest(models.classifier, features);
  const feasible = passProbability >= 0.5;
  
  // Predict PPA targets
  const predictions: { [target: string]: number } = {};
  for (const [target, regressor] of Object.entries(models.regressors)) {
    predictions[target] = evaluateForest(regressor, features);
  }
  
  return {
    passProbability,
    feasible,
    predictions,
  };
}
