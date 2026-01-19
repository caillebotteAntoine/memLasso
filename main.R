

rm(list = ls())
require(microbenchmark)

# devtools::build()
# devtools::install(".")
library("testDSLandAST")
devtools::load_all(".")

hello()
do_it(3)


set.seed(1)
b0 <- c(0.5, 1)
b1 <- c(2, 3)
y  <- b0 + b1 * 2
model_expr <- quote( y - b0 - b1 * 2 )


f <- function(b0, b1)
{
  for(i in 1:10000)
    out <- y - b0 - b1 * 2
  return(out)
}


fcpp <- function(){
  optimize_dsl(
    expr   = model_expr,
    data = list(y = y),
    params = list(b0 = b0, b1 = b1),
    n_iter = 10000
  )
}
fcpp()

microbenchmark::microbenchmark(f, fcpp, times = 100)





n <- 100
X <- matrix(rnorm(n*3),n,3)
beta <- matrix(c(1,2,3), nrow = 1)
y <-  beta %*% t(X) + rnorm(n)
rcppeigen_linear_regression(X,y)

