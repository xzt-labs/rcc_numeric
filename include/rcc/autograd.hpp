#pragma once
#include "linalg.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <unordered_set>
namespace rcc { namespace autodiff {
struct Node {
 explicit Node(Tensor<double> v):data(std::move(v)),grad(data.shape()){grad.fill(0.0);}
 Tensor<double> data,grad;
 std::vector<std::shared_ptr<Node>> parents;
 std::function<void()> backward_fn;
};
class Variable {
public:
 explicit Variable(Tensor<double> v,bool req=true):node_(std::make_shared<Node>(std::move(v))),req_(req){}
 const Tensor<double>& data()const{return node_->data;}
 const Tensor<double>& grad()const{return node_->grad;}
 Tensor<double>& mutable_data(){return node_->data;}
 bool requires_grad()const{return req_;}
 const std::vector<std::size_t>& shape()const{return node_->data.shape();}
 void zero_grad(){node_->grad.fill(0.0);}
 void backward(){
  if(node_->data.size()!=1)throw std::logic_error("backward requiere salida escalar");
  node_->grad.fill(1.0);std::vector<std::shared_ptr<Node>> order;std::unordered_set<Node*>seen;visit(node_,seen,order);
  for(auto i=order.rbegin();i!=order.rend();++i)if((*i)->backward_fn)(*i)->backward_fn();
 }
private:
 std::shared_ptr<Node>node_;bool req_;
 Variable(std::shared_ptr<Node>n,bool r):node_(std::move(n)),req_(r){}
 static void visit(const std::shared_ptr<Node>&n,std::unordered_set<Node*>&s,std::vector<std::shared_ptr<Node>>&o){if(!s.insert(n.get()).second)return;for(auto&p:n->parents)visit(p,s,o);o.push_back(n);}
 friend Variable add(const Variable&,const Variable&);friend Variable subtract(const Variable&,const Variable&);
 friend Variable multiply(const Variable&,const Variable&);friend Variable divide(const Variable&,const Variable&);
 friend Variable matmul(const Variable&,const Variable&);friend Variable linear(const Variable&,const Variable&,const Variable&);friend Variable relu(const Variable&);
 friend Variable sigmoid(const Variable&);friend Variable cross_entropy(const Variable&,const Variable&);friend Variable sum(const Variable&);friend Variable mean(const Variable&);
};
inline void check_shape(const Variable&a,const Variable&b){if(a.shape()!=b.shape())throw std::invalid_argument("Autograd requiere formas iguales");}
inline Variable add(const Variable&a,const Variable&b){
 check_shape(a,b);Tensor<double>v(a.shape());for(std::size_t i=0;i<v.size();++i){auto q=unravel_index(i,v.shape());v.at(q)=a.data().at(q)+b.data().at(q);}
 auto n=std::make_shared<Node>(std::move(v));bool ar=a.req_,br=b.req_;if(ar)n->parents.push_back(a.node_);if(br)n->parents.push_back(b.node_);auto x=a.node_,y=b.node_;
 n->backward_fn=[n,x,y,ar,br]{for(std::size_t i=0;i<n->grad.size();++i){auto q=unravel_index(i,n->grad.shape());double g=n->grad.at(q);if(ar)x->grad.at(q)+=g;if(br)y->grad.at(q)+=g;}};return Variable(n,ar||br);
}
inline Variable subtract(const Variable&a,const Variable&b){
 check_shape(a,b);Tensor<double>v(a.shape());for(std::size_t i=0;i<v.size();++i){auto q=unravel_index(i,v.shape());v.at(q)=a.data().at(q)-b.data().at(q);}
 auto n=std::make_shared<Node>(std::move(v));bool ar=a.req_,br=b.req_;if(ar)n->parents.push_back(a.node_);if(br)n->parents.push_back(b.node_);auto x=a.node_,y=b.node_;
 n->backward_fn=[n,x,y,ar,br]{for(std::size_t i=0;i<n->grad.size();++i){auto q=unravel_index(i,n->grad.shape());double g=n->grad.at(q);if(ar)x->grad.at(q)+=g;if(br)y->grad.at(q)-=g;}};return Variable(n,ar||br);
}
inline Variable multiply(const Variable&a,const Variable&b){
 check_shape(a,b);Tensor<double>v(a.shape());for(std::size_t i=0;i<v.size();++i){auto q=unravel_index(i,v.shape());v.at(q)=a.data().at(q)*b.data().at(q);}
 auto n=std::make_shared<Node>(std::move(v));bool ar=a.req_,br=b.req_;if(ar)n->parents.push_back(a.node_);if(br)n->parents.push_back(b.node_);auto x=a.node_,y=b.node_;
 n->backward_fn=[n,x,y,ar,br]{for(std::size_t i=0;i<n->grad.size();++i){auto q=unravel_index(i,n->grad.shape());double g=n->grad.at(q);if(ar)x->grad.at(q)+=g*y->data.at(q);if(br)y->grad.at(q)+=g*x->data.at(q);}};return Variable(n,ar||br);
}
inline Variable divide(const Variable&a,const Variable&b){
 check_shape(a,b);Tensor<double>v(a.shape());for(std::size_t i=0;i<v.size();++i){auto q=unravel_index(i,v.shape());v.at(q)=a.data().at(q)/b.data().at(q);}
 auto n=std::make_shared<Node>(std::move(v));bool ar=a.req_,br=b.req_;if(ar)n->parents.push_back(a.node_);if(br)n->parents.push_back(b.node_);auto x=a.node_,y=b.node_;
 n->backward_fn=[n,x,y,ar,br]{for(std::size_t i=0;i<n->grad.size();++i){auto q=unravel_index(i,n->grad.shape());double g=n->grad.at(q),d=y->data.at(q);if(ar)x->grad.at(q)+=g/d;if(br)y->grad.at(q)-=g*x->data.at(q)/(d*d);}};return Variable(n,ar||br);
}
inline Variable matmul(const Variable&a,const Variable&b){
 if(a.data().dimensions()!=2||b.data().dimensions()!=2||a.shape()[1]!=b.shape()[0])throw std::invalid_argument("matmul requiere matrices compatibles");
 auto n=std::make_shared<Node>(rcc::matmul(a.data(),b.data()));bool ar=a.req_,br=b.req_;if(ar)n->parents.push_back(a.node_);if(br)n->parents.push_back(b.node_);auto x=a.node_,y=b.node_;
 n->backward_fn=[n,x,y,ar,br]{for(std::size_t i=0;i<x->data.shape()[0];++i)for(std::size_t k=0;k<x->data.shape()[1];++k)for(std::size_t j=0;j<y->data.shape()[1];++j){double g=n->grad.at({i,j});if(ar)x->grad.at({i,k})+=g*y->data.at({k,j});if(br)y->grad.at({k,j})+=x->data.at({i,k})*g;}};return Variable(n,ar||br);
}
inline Variable linear(const Variable&input,const Variable&weight,const Variable&bias){
 if(input.data().dimensions()!=2||weight.data().dimensions()!=2||bias.data().dimensions()!=1||
    input.shape()[1]!=weight.shape()[0]||bias.shape()[0]!=weight.shape()[1])
  throw std::invalid_argument("linear requiere entrada [batch,in], peso [in,out] y bias [out]");
 auto value=rcc::matmul(input.data(),weight.data());
 for(std::size_t i=0;i<value.shape()[0];++i)for(std::size_t j=0;j<value.shape()[1];++j)value.at({i,j})+=bias.data().at({j});
 auto n=std::make_shared<Node>(std::move(value));bool ir=input.req_,wr=weight.req_,br=bias.req_;
 if(ir)n->parents.push_back(input.node_);if(wr)n->parents.push_back(weight.node_);if(br)n->parents.push_back(bias.node_);
 auto x=input.node_,w=weight.node_,b=bias.node_;
 n->backward_fn=[n,x,w,b,ir,wr,br]{
  for(std::size_t i=0;i<x->data.shape()[0];++i)for(std::size_t k=0;k<x->data.shape()[1];++k)for(std::size_t j=0;j<w->data.shape()[1];++j){
   double g=n->grad.at({i,j});if(ir)x->grad.at({i,k})+=g*w->data.at({k,j});if(wr)w->grad.at({k,j})+=x->data.at({i,k})*g;
  }
  if(br)for(std::size_t i=0;i<x->data.shape()[0];++i)for(std::size_t j=0;j<w->data.shape()[1];++j)b->grad.at({j})+=n->grad.at({i,j});
 };
 return Variable(n,ir||wr||br);
}
inline Variable relu(const Variable&a){
 Tensor<double>v(a.shape());for(std::size_t i=0;i<v.size();++i){auto q=unravel_index(i,v.shape());v.at(q)=std::max(0.0,a.data().at(q));}
 auto n=std::make_shared<Node>(std::move(v));bool req=a.req_;if(req)n->parents.push_back(a.node_);auto x=a.node_;
 n->backward_fn=[n,x,req]{if(!req)return;for(std::size_t i=0;i<n->grad.size();++i){auto q=unravel_index(i,n->grad.shape());if(x->data.at(q)>0)x->grad.at(q)+=n->grad.at(q);}};return Variable(n,req);
}
inline Variable sigmoid(const Variable&a){
 Tensor<double>v(a.shape());for(std::size_t i=0;i<v.size();++i){auto q=unravel_index(i,v.shape());double z=a.data().at(q);v.at(q)=z>=0?1/(1+std::exp(-z)):std::exp(z)/(1+std::exp(z));}
 auto n=std::make_shared<Node>(std::move(v));bool req=a.req_;if(req)n->parents.push_back(a.node_);auto x=a.node_;
 n->backward_fn=[n,x,req]{if(!req)return;for(std::size_t i=0;i<n->grad.size();++i){auto q=unravel_index(i,n->grad.shape());double z=n->data.at(q);x->grad.at(q)+=n->grad.at(q)*z*(1-z);}};return Variable(n,req);
}
inline Variable cross_entropy(const Variable&logits,const Variable&targets){
 if(logits.data().dimensions()!=2||targets.shape()!=logits.shape()||logits.shape()[0]==0||logits.shape()[1]==0)
  throw std::invalid_argument("cross_entropy requiere logits y targets 2D compatibles no vacios");
 const auto batch=logits.shape()[0],classes=logits.shape()[1];
 Tensor<double>prob(logits.shape());double total=0.0;
 for(std::size_t r=0;r<batch;++r){
  double maximum=logits.data().at({r,0});for(std::size_t c=1;c<classes;++c)maximum=std::max(maximum,logits.data().at({r,c}));
  double denominator=0.0;for(std::size_t c=0;c<classes;++c){prob.at({r,c})=std::exp(logits.data().at({r,c})-maximum);denominator+=prob.at({r,c});}
  for(std::size_t c=0;c<classes;++c){prob.at({r,c})/=denominator;const double target=targets.data().at({r,c});if(target!=0.0)total-=target*std::log(std::max(prob.at({r,c}),1e-15));}
 }
 Tensor<double>scalar(std::vector<std::size_t>{});scalar.at({})=total/static_cast<double>(batch);
 auto n=std::make_shared<Node>(std::move(scalar));bool lr=logits.req_,tr=targets.req_;if(lr)n->parents.push_back(logits.node_);if(tr)n->parents.push_back(targets.node_);
 auto l=logits.node_,t=targets.node_;n->backward_fn=[n,l,t,prob,batch,classes,lr,tr]{
  const double upstream=n->grad.at({})/static_cast<double>(batch);
  for(std::size_t r=0;r<batch;++r)for(std::size_t c=0;c<classes;++c){
   const double target=t->data.at({r,c}),p=prob.at({r,c});
   if(lr)l->grad.at({r,c})+=upstream*(p-target);
   if(tr)t->grad.at({r,c})-=upstream*std::log(std::max(p,1e-15));
  }
 };
 return Variable(n,lr||tr);
}
inline Variable sum(const Variable&a){
 Tensor<double>v(std::vector<std::size_t>{});double s=0;for(std::size_t i=0;i<a.data().size();++i)s+=a.data().at(unravel_index(i,a.shape()));v.at({})=s;
 auto n=std::make_shared<Node>(std::move(v));bool req=a.req_;if(req)n->parents.push_back(a.node_);auto x=a.node_;
 n->backward_fn=[n,x,req]{if(!req)return;for(std::size_t i=0;i<x->grad.size();++i)x->grad.at(unravel_index(i,x->grad.shape()))+=n->grad.at({});};return Variable(n,req);
}
inline Variable mean(const Variable&a){
 if(!a.data().size())throw std::invalid_argument("mean no admite tensor vacio");
 auto r=sum(a);double f=1.0/static_cast<double>(a.data().size());r.mutable_data().at({})*=f;auto n=r.node_;auto old=n->backward_fn;
 n->backward_fn=[n,old,f]{n->grad.at({})*=f;old();n->grad.at({})/=f;};return r;
}
}}
