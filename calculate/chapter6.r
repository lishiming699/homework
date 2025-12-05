# ==============================================================================
# 第6章 Bootstrap 和 Jackknife - 上机实验代码
# ==============================================================================

# 1. 初始化参数 (根据题目要求) [cite: 6]
set.seed(123) # 设置随机种子以保证结果可复现
A_true <- 10
b_true <- 1
sigma_true <- 1
x <- -10:10   # 样本点 xi = -10, -9, ..., 10
n <- length(x)

# 定义 Logistic 模型函数
logistic_model <- function(x, A, b) {
  A / (1 + exp(-b * x))
}

# ==============================================================================
# 第一部分：生成一组样本并进行 Bootstrap 估计 [cite: 6]
# ==============================================================================

# 1.1 模拟一组真实的观测数据 (y_obs)
error <- rnorm(n, mean = 0, sd = sigma_true)
y_obs <- logistic_model(x, A_true, b_true) + error

# 1.2 使用非线性最小二乘法 (NLS) 进行初步估计
#我们需要给 A 和 b 一个初始猜测值 (start)，这里假设我们猜得比较准
fit_orig <- nls(y_obs ~ A / (1 + exp(-b * x)), 
                start = list(A = 9, b = 0.8)) 

# 提取原始估计值
coef_orig <- coef(fit_orig)
A_est <- coef_orig["A"]
b_est <- coef_orig["b"]
# 估计 sigma^2 (使用残差均方)
sigma2_est <- sum(residuals(fit_orig)^2) / n # 或者用 n-2

cat("--- 原始样本估计值 ---\n")
cat("A:", round(A_est, 4), " b:", round(b_est, 4), " sigma^2:", round(sigma2_est, 4), "\n\n")

# 1.3 Bootstrap 方法 (残差 Bootstrap)
B <- 1000 # Bootstrap 次数
boot_results <- matrix(NA, nrow = B, ncol = 3)
colnames(boot_results) <- c("A", "b", "sigma2")

# 计算原始预测值和残差
y_preds <- predict(fit_orig)
resids <- residuals(fit_orig)

for(i in 1:B) {
  # (1) 重抽样残差
  resid_star <- sample(resids, n, replace = TRUE)
  
  # (2) 生成 Bootstrap 响应变量 y*
  y_star <- y_preds + resid_star
  
  # (3) 重新拟合模型
  # 使用 tryCatch 防止个别随机数据导致 nls 不收敛
  try({
    fit_boot <- nls(y_star ~ A / (1 + exp(-b * x)), 
                    start = list(A = A_est, b = b_est),
                    control = nls.control(maxiter = 100, warnOnly = TRUE))
    
    # 保存参数
    est_coefs <- coef(fit_boot)
    est_sigma2 <- sum(residuals(fit_boot)^2) / n
    boot_results[i, ] <- c(est_coefs["A"], est_coefs["b"], est_sigma2)
  }, silent = TRUE)
}

# 去除可能未收敛的 NA 行
boot_results <- na.omit(boot_results)

# 1.4 计算 Bootstrap 的标准误差 (SE) 和 偏差 (Bias)
boot_se <- apply(boot_results, 2, sd)
boot_mean <- apply(boot_results, 2, mean)
# 偏差 = Bootstrap均值 - 原始估计值
boot_bias <- boot_mean - c(A_est, b_est, sigma2_est)

cat("--- Bootstrap 结果 (B=1000) ---\n")
print(round(rbind(SE = boot_se, Bias = boot_bias), 4))


# ==============================================================================
# 第二部分：Monte Carlo 模拟 (重复生成 N 组模型样本) 
# ==============================================================================

N <- 1000 # 重复生成的组数 (题目要求 N)
mc_results <- matrix(NA, nrow = N, ncol = 3)
colnames(mc_results) <- c("A", "b", "sigma2")

# 开始循环：每一次都生成全新的数据
for(j in 1:N) {
  # (1) 每次生成全新的误差项 (这是与 Bootstrap 最大的区别)
  # 注意：这里是从真实分布 N(0, sigma_true) 中抽取
  e_new <- rnorm(n, mean = 0, sd = sigma_true)
  
  # 生成新的 y 值
  y_new <- logistic_model(x, A_true, b_true) + e_new
  
  # (2) 拟合模型
  try({
    # 使用 tryCatch 防止不收敛报错中断循环
    fit_mc <- nls(y_new ~ A / (1 + exp(-b * x)), 
                  start = list(A = A_true, b = b_true), # 为了节省时间，可以用真值做起点
                  control = nls.control(maxiter = 100, warnOnly = TRUE))
    
    # 提取参数
    est_coefs <- coef(fit_mc)
    est_sigma2 <- sum(residuals(fit_mc)^2) / n
    mc_results[j, ] <- c(est_coefs["A"], est_coefs["b"], est_sigma2)
  }, silent = TRUE)
}

# 去除未收敛的空行
mc_results <- na.omit(mc_results)

# 计算 Monte Carlo 的标准误差 (SE) 和 偏差 (Bias)
# 注意：这里的偏差是相对于“真实参数” (A_true, b_true)
mc_se <- apply(mc_results, 2, sd)
mc_mean <- apply(mc_results, 2, mean)
mc_bias <- mc_mean - c(A_true, b_true, sigma_true^2) # sigma^2 的真值是 1

cat("\n--- Monte Carlo 结果 (N=1000) ---\n")
print(round(rbind(SE = mc_se, Bias = mc_bias), 4))

# ==============================================================================
# 第三部分：结果对比 (题目要求对比 Bootstrap 和 Monte Carlo) 
# ==============================================================================

cat("\n--- 最终对比: Bootstrap (第1问) vs Monte Carlo (第2问) ---\n")
comparison <- data.frame(
  Parameter = c("A", "b", "sigma2"),
  Boot_SE = boot_se,       # 来自第1问的结果
  MC_SE = mc_se,           # 来自第2问的结果
  Diff_SE = abs(boot_se - mc_se), # 查看两者差距
  Boot_Bias = boot_bias,
  MC_Bias = mc_bias
)

# 修正代码：只对第2列到最后一列（数字列）进行四舍五入
comparison[, -1] <- round(comparison[, -1], 4)

# 然后直接打印
print(comparison)
