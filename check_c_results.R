rm(list = ls());
graphics.off();


require(dplyr)
require(ggplot2)
require(reshape2)
require(nlme)

set.seed(123)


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


a <- read.table("ind_param_0.csv", sep = ";", dec = ".", header = T)

head(a)

a %>% melt(id = "iteration") %>%
  # mutate(value = value - rep(unique(data$a),max(iteration)+1))  %>%
  # filter(iteration > 250) %>%

  ggplot(aes(iteration, value, col = variable)) +
  geom_line() +
  theme(legend.position = "null")

x <- a[nrow(a),2:ncol(a)] %>% t
mean(x); var(x)




par_ind1 <- read.table("ind_param_1.csv", sep = ";", dec = ".", header = T)

par_ind1 %>% melt(id = "iteration") %>%

  ggplot(aes(iteration, value, col = variable)) +
  geom_line() +
  theme(legend.position = "null")

x <- par_ind1[nrow(par_ind1),2:ncol(par_ind1)] %>% t
mean(x); var(x)
