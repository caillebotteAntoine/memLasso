rm(list = ls());
graphics.off();


require(dplyr)
require(ggplot2)
require(reshape2)
require(nlme)

set.seed(123)

N <- 100
J <- 8
P <- 10

data  <- data.frame(
  time = rep(seq(1,9,length.out = J),N),
  id = rep(1:N, each = J)
)


phi1 <- rnorm(N, mean = 2, sd = 0.05)
phi2 <- rnorm(N, mean = 4, sd = 0.01)
phi3 <- rnorm(N, mean = 0.8, sd = 0.05)


model_expr <- quote(phi1 / ( 1 + exp( (phi2 - time) / phi3 ) ))
data$Y = phi1 / ( 1 + exp( (phi2 - data$time) / phi3 ) )

data %>%
  ggplot(aes(time, Y, col = factor(id))) +
  geom_line() +
  theme(legend.position = "NULL")

model <- as.formula(call("~", quote(Y), model_expr))

fit <- nlme(Y~phi1 / ( 1 + exp( (phi2 - time) / phi3,
            data = data,
            fixed = phi1 + phi2 + phi3 ~ 1
            )









