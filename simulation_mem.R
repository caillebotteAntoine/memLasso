rm(list = ls());
graphics.off();


require(dplyr)
require(ggplot2)
require(reshape2)
require(nlme)

set.seed(123)

N <- 100
J <- 8
P <- 3

data  <- data.frame(
  time = rep(seq(1,9,length.out = J),N),
  id = rep(1:N, each = J)
)


phi1 <- rnorm(N, mean = 2, sd = 0.1)
X <- matrix(runif(N*P, -1,1), nrow = N,P)
beta <- c(c(-2,2,1)/4, rep(0, P-3))
phi2 <- rnorm(N, mean = 4, sd = 0.1) + as.vector(X %*% beta)
phi3 <- rnorm(N, mean = 0.8, sd = 0.2)


model_expr <- quote(phi1 / ( 1 + exp( (phi2 - time) / phi3 ) ))
data$Y = phi1 / ( 1 + exp( (phi2 - data$time) / phi3 ) ) + rnorm(N*J, sd = 0.1)

data %>%
  ggplot(aes(time, Y, col = factor(id))) +
  geom_line() +
  theme(legend.position = "NULL")

model <- as.formula(call("~", quote(Y), model_expr))

fit <- nlme(Y~phi1 / ( 1 + exp( (phi2 - time) / phi3 ) ),
            data = data,
            fixed = phi1 + phi2 + phi3 ~ 1,
            random = phi1 + phi2 + phi3 ~ 1|id,
            start = c(phi1 = 1, phi2= 1, phi3= 1)
            )

fit



# ============================================================================ #
N <- 100
J <- 8
P <- 3

data  <- data.frame(
  time = rep(0:(J-1),N),
  id = rep(1:N, each = J)
)


phi1 <- rnorm(N, mean = 2, sd = 1)
phi2 <- rnorm(N, mean = 4, sd = 2)


model_expr <- quote(phi1 + phi2 * time)
data$Y = rep(phi1, each = J) + rep(phi2, each = J) * data$time + rnorm(N*J, sd = 1)

data %>%
  ggplot(aes(time, Y, col = factor(id))) +
  geom_line() +
  theme(legend.position = "NULL")

model <- as.formula(call("~", quote(Y), model_expr))

fit <- nlme(model,#Y~phi1 + phi2 * time,
            data = data,
            fixed = phi1 + phi2  ~ 1,
            random = phi1 + phi2 ~ 1|id,
            start = c(phi1 = 1, phi2= 1)
)

fit

VarCorr(fit)




