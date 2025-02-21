######################################################################
# Supplementary file to the paper:
# Conserved mechanical hallmark guides four-way
# junction avoidance at plant cytokinesis
######################################################################
# Authors: Elsa Gascon, Camila Goldy, Alexis Lebecq,
# Guillaume Cerutti, Vincent Bayle, Florian Gacon, Amelie Bauer,
# Aurelie Fangain, Romain Azais, Olivier Ali, Marie-Cecile Caillaud
######################################################################
# Statistical analysis of bias in junction location (1/2)
# Romain Azais
# November 2024
# First part: A.thaliana, N.benthamiana, Petunia, N.tabacum
######################################################################

library('readxl')
library('stats')

######################################################################
# read data

dat_t = read_excel("data/3wj_all_species_summary.xlsx") # put the address of the data here
dat_t = dat_t[,2:4]
names(dat_t) = c("species","short","long")
species = unique(dat_t$species)

######################################################################
# plot data

for (s in species){
  dat_s = as.matrix(dat_t[dat_t$species==s,2:3])
  dat = as.vector(c(dat_s[,1],dat_s[,2]))
  n = length(dat)

  # Confidence interval: short lengths
  mg = mean(dat_s[,1])
  stg = sd(dat_s[,1])
  marg = stg* qt ( 0.975 ,df=n/2- 1 ) / sqrt(n/2)
  
  # Confidence interval: long lengths
  md = mean(dat_s[,2])
  std = sd(dat_s[,2])
  mard = std* qt ( 0.975 ,df=n/2- 1 ) / sqrt(n/2)
  
  par(mfrow=c(1,2),cex=1.25)
  hist(dat,nclass=30,col='white',main=paste('Original data |',s),xlab='Lengths')
  plot(dat,main=paste('Original data |',s),ylab='Lengths',ylim=c(0,15))

  lines(c(1,n/2),c(mg-marg,mg-marg),lwd=3,col="red")
  lines(c(1,n/2),c(mg+marg,mg+marg),lwd=3,col="red")
  
  lines(c(n/2+1,n),c(md-mard,md-mard),lwd=3,col="red")
  lines(c(n/2+1,n),c(md+mard,md+mard),lwd=3,col="red")
  abline(v=n/2+0.5,lty=2)
  
  print('------')
  print(s)
  print(t.test(dat_s[,1],dat_s[,2],paried=TRUE,alternative="less"))
  print(md/mg)
}

######################################################################
# sorting bias?

nb_replicates = 200
flag_plot = FALSE

res = list()
for (s in species){

  tab = c()
  for (rep in 1:nb_replicates){
  
    dat_s = as.matrix(dat_t[dat_t$species==s,2:3])
    dat = as.vector(c(dat_s[,1],dat_s[,2]))
    n = length(dat)
    
    # Original data
    mg = mean(dat_s[,1])
    stg = sd(dat_s[,1])
    marg = stg* qt ( 0.975 ,df=n/2- 1 ) / sqrt(n/2)
    
    md = mean(dat_s[,2])
    std = sd(dat_s[,2])
    mard = std* qt ( 0.975 ,df=n/2- 1 ) / sqrt(n/2)
    
    ref = md - mg
    
    # Resampling
    sdat2 = dat
    sdat2 = sdat2[sample(1:length(sdat2))]
  
    sdat2_1 = c()
    sdat2_2 = c()
    for (i in 1:(length(sdat2)/2)){
      a = sdat2[i]
      b = sdat2[length(sdat2)/2+i]
      if (a<b){
        sdat2_1 = c(sdat2_1 , a)
        sdat2_2 = c(sdat2_2 , b)
      } else {
        sdat2_1 = c(sdat2_1 , b)
        sdat2_2 = c(sdat2_2 , a)
      }
    }
    sdat2 = c(sdat2_1,sdat2_2)
    
    dat_s2 = cbind( sdat2[1:(n/2)] , sdat2[(n/2+1):n] )
    
    mg2 = mean(dat_s2[,1])
    stg2 = sd(dat_s2[,1])
    marg2 = stg2* qt ( 0.975 ,df=n/2- 1 ) / sqrt(n/2)
    
    md2 = mean(dat_s2[,2])
    std2 = sd(dat_s2[,2])
    mard2 = std2* qt ( 0.975 ,df=n/2- 1 ) / sqrt(n/2)
    
    if (flag_plot){
      par(mfrow=c(1,2))
      plot(dat,main=paste('Original data |',s),ylab='Lengths',ylim=c(0,25))
      lines(c(1,n/2),c(mg-marg,mg-marg),lwd=3,col="red")
      lines(c(1,n/2),c(mg+marg,mg+marg),lwd=3,col="red")
  
      lines(c(n/2+1,n),c(md-mard,md-mard),lwd=3,col="red")
      lines(c(n/2+1,n),c(md+mard,md+mard),lwd=3,col="red")
      abline(v=n/2+0.5,lty=2)
    
      plot(sdat2,ylab='Lengths',main='Simulated data (resampling)',ylim=c(0,25))
      lines(c(1,n/2),c(mg2-marg2,mg2-marg2),lwd=3,col="red")
      lines(c(1,n/2),c(mg2+marg2,mg2+marg2),lwd=3,col="red")
  
      lines(c(n/2+1,n),c(md2-mard2,md2-mard2),lwd=3,col="red")
      lines(c(n/2+1,n),c(md2+mard2,md2+mard2),lwd=3,col="red")
      abline(v=n/2+0.5,lty=2)
    }
    
    diff = md2-mg2
    tab = c(tab , diff)
  }
  res_s = list()
  res_s[["ref"]] = ref
  res_s[["diff"]] = tab
  res[[s]] = res_s
}

######################################################################

par(mfrow=c(2,2),cex=1.25)
for (s in species){
  hist(res[[s]]$diff,col="white",xlim=c(1,6),ylim=c(0,70),main=s,xlab="Difference")
  abline(v=res[[s]]$ref,lwd=2,col="red")
}

######################################################################
# estimation of bias

sd_bias = 0.1

resampling_with_bias = function(s , bias , nb_replicates , flag_plot = FALSE)
{
  tab = c()
  for (rep in 1:nb_replicates){
    
    dat_s = as.matrix(dat_t[dat_t$species==s,2:3])
    dat = as.vector(c(dat_s[,1],dat_s[,2]))
    n = length(dat)
    
    # Original data
    mg = mean(dat_s[,1])
    stg = sd(dat_s[,1])
    marg = stg* qt ( 0.975 ,df=n/2- 1 ) / sqrt(n/2)
    
    md = mean(dat_s[,2])
    std = sd(dat_s[,2])
    mard = std* qt ( 0.975 ,df=n/2- 1 ) / sqrt(n/2)
    
    ref = md - mg
    
    # Resampling with bias (from total lengths)
    lgs = dat[1:(n/2)] + dat[(n/2+1):n]
    lgs = lgs[sample(1:(n/2))]
    
    sdat3_1 = c()
    sdat3_2 = c()
    vec_r = c()
    for (i in 1:(n/2)){
      l = lgs[i]
      r = -1
      while (r<0 | r>1){
        r = rnorm(1,mean = 0.5-bias,sd=sd_bias)
      }
      vec_r = c(vec_r , min(r,0.5))

      l1 = l*r
      l2 = (1-r)*l

      sdat3_1 = c(sdat3_1 , l1)
      sdat3_2 = c(sdat3_2 , l2)
    }
    sdat3 = c(sdat3_1, sdat3_2)
    
    dat_s3 = cbind( sdat3[1:(n/2)] , sdat3[(n/2+1):n] )
    
    mg3 = mean(dat_s3[,1])
    stg3 = sd(dat_s3[,1])
    marg3 = stg3* qt ( 0.975 ,df=n/2- 1 ) / sqrt(n/2)
    
    md3 = mean(dat_s3[,2])
    std3 = sd(dat_s3[,2])
    mard3 = std3* qt ( 0.975 ,df=n/2- 1 ) / sqrt(n/2)
    
    if (flag_plot){
      par(mfrow=c(1,2))
      plot(dat,main=paste('Original data |',s),ylab='Lengths',ylim=c(0,25))
      lines(c(1,n/2),c(mg-marg,mg-marg),lwd=3,col="red")
      lines(c(1,n/2),c(mg+marg,mg+marg),lwd=3,col="red")
      
      lines(c(n/2+1,n),c(md-mard,md-mard),lwd=3,col="red")
      lines(c(n/2+1,n),c(md+mard,md+mard),lwd=3,col="red")
      abline(v=n/2+0.5,lty=2)
      
      plot(sdat3,ylab='Lengths',main='Simulated data (resampling with bias)',ylim=c(0,25))
      lines(c(1,n/2),c(mg3-marg3,mg3-marg3),lwd=3,col="red")
      lines(c(1,n/2),c(mg3+marg3,mg3+marg3),lwd=3,col="red")
      
      lines(c(n/2+1,n),c(md3-mard3,md3-mard3),lwd=3,col="red")
      lines(c(n/2+1,n),c(md3+mard3,md3+mard3),lwd=3,col="red")
      abline(v=n/2+0.5,lty=2)
    }
    
    diff = md3 - mg3
    tab = c(tab , diff)
  }
  res_s = list()
  res_s[["ref"]] = ref
  res_s[["diff"]] = tab
  res[[s]] = res_s
  
  res_s
}

######################################################################

par(mfrow=c(2,2),cex=1.25)
for (s in species){
  print(s)
  
  bi_candidates = seq(from=0.05,to=0.4,by=0.0025)
  lst_err = c()
  lst_res = list()
  
  cc = 0
  for (bi in bi_candidates){
    cc = cc + 1
    
    res_s = resampling_with_bias(s , bi , 200 , FALSE)
    err = abs(mean(res_s$diff) - res_s$ref)
    lst_err = c(lst_err , err)
    lst_res[[cc]] = res_s
  }
  bias = bi_candidates[which.min(lst_err)]
  res = lst_res[[which.min(lst_err)]]

  hist(res$diff,col="white",xlim=c(1,6),ylim=c(0,70),main=paste(s,"|","bias =",bias),xlab="Difference")
  abline(v=res$ref,lwd=2,col="red")
}

######################################################################

par(mfrow=c(1,1),cex=1.25)
ci = 0
for (s in species){
  ci = ci + 1
  ratio_s = dat_t$short[dat_t$species == s] / (dat_t$short[dat_t$species == s] + dat_t$long[dat_t$species == s])
  if (ci == 1){
    boxplot(ratio_s,add=FALSE,at=ci,xlim=c(0.5,4.5),col='white',ylim=c(0,0.5),ylab='Ratio')
  } else {
    boxplot(ratio_s,add=TRUE,at=ci,col='white')
  }
}
abline(h=0.5-0.1375,col='red',lwd=2)
abline(h=0.5-0.165,col='red',lwd=2)
axis(1, at=1:length(species), labels=species)

######################################################################
# examples

par(mfrow=c(2,2),cex=1.25)
resampling_with_bias("A.thaliana" , 0.1375 , 1 , TRUE)
resampling_with_bias("N.benthamiana" , 0.165 , 1 , TRUE)
resampling_with_bias("Petunia" , 0.1575 , 1 , TRUE)
resampling_with_bias("N.tabacum" , 0.165 , 1 , TRUE)

######################################################################