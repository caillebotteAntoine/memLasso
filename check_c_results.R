rm(list = ls());
graphics.off();


require(dplyr)
require(ggplot2)
require(reshape2)
require(nlme)

set.seed(123)

# ============================================================================ #

data <- read.table("data.csv", sep = ";", dec = ".", header = T) %>%
  rename(Y = X0,
         time = X1,
         b = X2,
         a = X3,
         id = X4)

data %>% summary
var(data$a)
var(data$b)

data %>%
  ggplot(aes(time, Y, col = factor(id))) +
  geom_line() +
  theme(legend.position = "null")

# ============================================================================ #

fit <- nlme(Y ~ a + b *  time,
            data = data,
            fixed = a + b  ~ 1,
            random = a + b ~ 1|id,
            start = c(a = 1, b= 1)
)

fit
VarCorr(fit)

InParams <- as.data.frame(t(t(ranef(fit)) + fixef(fit)))

require(memLasso)
devtools::load_all(".")


optimize_dsl(
  expr = quote(a + b *  time),
  data = list(y = data$Y, time = data$time),
  params = list(a = InParams$a, b = InParams$b),
  id_mapping = data$id,
  n_iter = 1
)

fixef(fit)

# ============================================================================ #

LoadLogIndParam <- function(k){
  ind_para <- read.table(paste0("log_ind_param_", k, ".csv"),
                         sep = ";", dec = ".", header = T) %>%
    rename(proposal_sd = X0)

  # head(ind_para) %>% print

  gg <- ind_para %>% melt(id = c("iteration", "proposal_sd")) %>%
    rename(X = value, id = variable) %>%
    melt(id = c("iteration", "id")) %>%
    # mutate(value = value - rep(unique(data$a),max(iteration)+1))  %>%
    # filter(iteration > 250) %>%

    ggplot(aes(iteration, value, col = id)) +
    geom_line() +
    theme(legend.position = "null") +
    facet_wrap(~variable, nrow = 2)

  print(gg)

  x <- ind_para[nrow(ind_para),2:ncol(ind_para)] %>% t
  print(c(mean(x), var(x)))
  return(ind_para)
}

# ============================================================================ #

ind_param_0 <- LoadLogIndParam(0)
ind_param_1 <- LoadLogIndParam(1)

a_hat = ind_param_0 %>%
  filter(iteration == max(iteration)) %>%
  select(-iteration, -proposal_sd) %>% as.numeric

b_hat = ind_param_1 %>%
  filter(iteration == max(iteration)) %>%
  select(-iteration, -proposal_sd) %>% as.numeric

data %>%
  mutate(
    a_hat = a_hat %>% rep(each = 5),
    b_hat = b_hat %>% rep(each = 5),
    Y_hat = a_hat + b_hat * time
    )  %>%

  ggplot(aes(time, Y - Y_hat, col = factor(id))) +
  geom_line() +
  theme(legend.position = "null")


# ============================================================================ #

theta <- read.table("log_theta.csv", sep = ";", dec = ".", header = T) %>%
  rename(
    a = X0, b = X1,
   Gamma2a = X2, Gamma2b = X3, Gammaab = X4,
   sigma2 = X5
   )

theta %>% melt(id = "iteration") %>%

  ggplot(aes(iteration, value, col = factor(variable))) +
  geom_line()

tail(theta)

# ============================================================================ #


theta <- read.table("log_theta.csv", sep = ";", dec = ".", header = T) %>%
  rename(a = X0, b = X1, Gamma2a = X2, Gamma2b = X3, Gammaab = X4, sigma2 = X5)

theta %>% melt(id = "iteration") %>%

  ggplot(aes(iteration, value, col = factor(variable))) +
  geom_line()

tail(theta)


# ============================================================================ #


grad <- read.table("log_grad.csv", sep = ";", dec = ".", header = T) %>%
  rename(a = X0, b = X1, Gamma2a = X2, Gamma2b = X3, Gammaab = X4, sigma2 = X5)

grad %>% melt(id = "iteration") %>%

  ggplot(aes(iteration, value, col = factor(variable))) +
  geom_line() +
  facet_wrap(~variable, scale = "free")

grad[2:ncol(grad)] <- grad[2:ncol(grad)] %>% apply(2, function(x) x/cumsum(x))

grad %>% melt(id = "iteration") %>%

  ggplot(aes(iteration, value, col = factor(variable))) +
  geom_line() +
  facet_wrap(~variable, scale = "free")

head(grad)









