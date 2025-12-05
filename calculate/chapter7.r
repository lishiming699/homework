# ==============================================================================
# 第一题：Bayes 推断 - Metropolis-Hastings 抽样
# ==============================================================================

# 1. 定义未归一化的后验密度函数 (Target Distribution)
# 公式来源：课件第27页 
posterior_kernel <- function(beta) {
  # 数据: x2=72, x3=45, x4=34, x5=17
  # 核函数: (1-beta)^x2 * (1-2beta)^x3 * beta^(x4+x5)
  # 约束: beta 必须在 (0, 0.5) 之间
  if (beta <= 0 || beta >= 0.5) {
    return(0)
  } else {
    return((1 - beta)^72 * (1 - 2 * beta)^45 * beta^(34 + 17))
  }
}

# 2. Metropolis-Hastings 采样函数
# 建议分布 T(y|x) ~ Uniform(0, 0.5) 
run_mh_chain <- function(n_iter, init_val) {
  beta_samples <- numeric(n_iter)
  beta_samples[1] <- init_val
  accept_count <- 0
  
  for (t in 2:n_iter) {
    current_beta <- beta_samples[t-1]
    
    # 从建议分布 U(0, 0.5) 中抽取候选值 y
    proposal_beta <- runif(1, 0, 0.5)
    
    # 计算接受概率 r 
    # 因为建议分布是对称的(独立均匀分布)，r = pi(y) / pi(x)
    ratio <- posterior_kernel(proposal_beta) / posterior_kernel(current_beta)
    r <- min(1, ratio)
    
    # 决定是否接受
    u <- runif(1)
    if (u <= r) {
      beta_samples[t] <- proposal_beta
      accept_count <- accept_count + 1
    } else {
      beta_samples[t] <- current_beta
    }
  }
  
  return(list(samples = beta_samples, acceptance_rate = accept_count / (n_iter - 1)))
}

# 3. 运行模拟 (从不同初值出发)
set.seed(2025)
N <- 10000      # 链长
burn_in <- 1000 # 预烧期

# 尝试三个不同的初值: 0.1, 0.25, 0.4
initial_values <- c(0.1, 0.25, 0.4)
results <- list()

cat("--- 第一题：MH 算法结果 ---\n")
for (init in initial_values) {
  res <- run_mh_chain(N, init)
  # 去除预烧期
  clean_samples <- res$samples[(burn_in + 1):N]
  mean_est <- mean(clean_samples)
  sd_est <- sd(clean_samples)
  
  cat(sprintf("初值: %.2f | 后验均值估计: %.5f | 标准差: %.5f | 接受率: %.2f%%\n", 
              init, mean_est, sd_est, res$acceptance_rate * 100))
  
  results[[paste0("init_", init)]] <- res$samples
}

# 简单绘制路径图检查收敛性 (以初值 0.1 为例)
plot(results[[1]], type = "l", main = "Trace Plot (Init=0.1)", ylab = "Beta", xlab = "Iteration")
abline(h = mean(results[[1]][(burn_in+1):N]), col = "red", lwd = 2)



# ==============================================================================
# 第二题：Gibbs 抽样 (基于课件例 7.8)
# ==============================================================================

# 1. 参数设置
n <- 20
alpha <- 0.5
beta_param <- 0.5
N_gibbs <- 10000  # 抽样次数
burn_in_gibbs <- 1000 # 预烧期

# 2. 初始化存储向量
X_chain <- numeric(N_gibbs)
Y_chain <- numeric(N_gibbs)

# 随机初始值
set.seed(123)
Y_chain[1] <- runif(1) 
# X 的初始值依赖于 Y
X_chain[1] <- rbinom(1, n, Y_chain[1])

# 3. Gibbs 采样循环
# 核心思想：轮流从全条件分布中抽样
for (t in 2:N_gibbs) {
  # (1) 更新 X: 从 Binomial(n, y_{t-1}) 抽样
  # 利用上一步的 Y 值
  X_chain[t] <- rbinom(1, size = n, prob = Y_chain[t-1])
  
  # (2) 更新 Y: 从 Beta(x_t + alpha, n - x_t + beta) 抽样
  # 利用刚刚更新的 X 值
  shape1 <- X_chain[t] + alpha
  shape2 <- n - X_chain[t] + beta_param
  Y_chain[t] <- rbeta(1, shape1, shape2)
}

# 4. 结果分析与绘图
# 去除预烧期
Y_samples <- Y_chain[(burn_in_gibbs + 1):N_gibbs]

cat("\n--- 第二题：Gibbs 抽样结果 ---\n")
cat("Y 的样本均值:", round(mean(Y_samples), 4), "\n")
cat("Beta(0.5, 0.5) 理论均值:", alpha / (alpha + beta_param), "\n")

# 绘制直方图与理论密度曲线对比
#如果模拟正确，浅蓝色的直方图应该完美贴合红色的理论曲线
hist(Y_samples, breaks = 50, freq = FALSE, col = "lightblue", 
     main = "Histogram of Y samples vs Target Beta(0.5, 0.5)",
     xlab = "Y", ylim = c(0, 3.5))

# 添加理论密度曲线 Beta(0.5, 0.5)
# Beta(0.5, 0.5) 是典型的 U 型分布（两头高，中间低）
curve(dbeta(x, alpha, beta_param), col = "red", lwd = 2, add = TRUE)

legend("top", legend = c("Simulation (Hist)", "Theory (Beta)"), 
       col = c("lightblue", "red"), lwd = c(10, 2), bty = "n")

