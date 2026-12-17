/* Android Shion transformer: incremental untied positional embeddings, tied output. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

typedef struct {
    const float *weights;
    size_t bytes;
    int vocab, context, width, heads, layers, pos;
    float *keys, *values, *scratch;
} Model;

static float dot(const float *a, const float *b, int n) {
    int i = 0;
    float sum = 0.f;
#ifdef __aarch64__
    float32x4_t t0 = vdupq_n_f32(0.f), t1 = t0, t2 = t0, t3 = t0;
    for (; i + 15 < n; i += 16) {
        t0 = vfmaq_f32(t0, vld1q_f32(a+i), vld1q_f32(b+i));
        t1 = vfmaq_f32(t1, vld1q_f32(a+i+4), vld1q_f32(b+i+4));
        t2 = vfmaq_f32(t2, vld1q_f32(a+i+8), vld1q_f32(b+i+8));
        t3 = vfmaq_f32(t3, vld1q_f32(a+i+12), vld1q_f32(b+i+12));
    }
    sum = vaddvq_f32(vaddq_f32(vaddq_f32(t0,t1),vaddq_f32(t2,t3)));
#endif
    for (; i < n; ++i) sum += a[i]*b[i];
    return sum;
}

static void matvec(const float *weights, const float *bias, const float *src, float *dst, int in, int out) {
    for (int i=0; i<out; ++i) dst[i] = dot(weights+(size_t)i*in,src,in) + (bias ? bias[i] : 0.f);
}

static void normalize(const float *src, float *dst, const float *gain, const float *bias, int n) {
    float mean=0.f,var=0.f;
    for (int i=0; i<n; ++i) mean+=src[i];
    mean/=n;
    for (int i=0; i<n; ++i) { float d=src[i]-mean; var+=d*d; }
    float inv=1.f/sqrtf(var/n+1.e-5f);
    for (int i=0; i<n; ++i) dst[i] = (src[i]-mean)*inv*gain[i]+bias[i];
}

void shion_free(Model *m) {
    if (!m) return;
    if (m->weights) munmap((void *)m->weights,m->bytes);
    free(m->keys); free(m->values); free(m->scratch);
    free(m);
}

Model *shion_load(const char *file, int vocab, int context, int width, int heads, int layers) {
    if (vocab<260 || vocab>4260 || context<64 || context>1024 ||
        width<64 || width>1024 || heads<1 || heads>32 || width%heads ||
        layers<1 || layers>24) return NULL;
    size_t w=(size_t)width;
    size_t count=(vocab+context)*w + layers*(12*w*w+13*w) + 2*w;
    size_t bytes=count*sizeof(float);
    if(bytes>268435456u) return NULL;
    Model *m=calloc(1,sizeof(Model));
    if (!m) return NULL;
    m->vocab=vocab; m->context=context; m->width=width; m->heads=heads; m->layers=layers; m->bytes=bytes;
    int fd=open(file,O_RDONLY);
    if(fd<0) { shion_free(m); return NULL; }
    struct stat st;
    if (fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size!=(off_t)bytes) {
        close(fd); shion_free(m); return NULL;
    }
    void *data=mmap(NULL,bytes,PROT_READ,MAP_PRIVATE,fd,0);
    close(fd);
    if(data==MAP_FAILED) { shion_free(m); return NULL; }
    m->weights=data;
    size_t cache=w*context*layers;
    m->keys=malloc(cache*sizeof(float));
    m->values=malloc(cache*sizeof(float));
    m->scratch=malloc((11*w+context)*sizeof(float));
    if(!m->keys || !m->values || !m->scratch) { shion_free(m); return NULL; }
    return m;
}

void shion_reset(Model *m) { if (m) m->pos=0; }

int shion_step(Model *m, int token, float *logits) {
    if (!m || token<0 || token>=m->vocab || m->pos>=m->context) return -1;
    int w=m->width, pos=m->pos++;
    float *x=m->scratch,*norm=x+w,*qkv=norm+w,*av=qkv+3*w,*delta=av+w,*mlp=delta+w,*scores=mlp+4*w;
    const float *token_emb=m->weights+(size_t)token*w;
    const float *pos_emb=m->weights+(size_t)(m->vocab+pos)*w;
    for (int i=0;i<w;++i) x[i]=token_emb[i]+pos_emb[i];
    const float *p=m->weights+(size_t)(m->vocab+m->context)*w;
    int hw=w/m->heads;
    float scale=1.f/sqrtf(hw);
    for (int b=0;b<m->layers;++b) {
        normalize(x,norm,p,p+w,w); p+=2*w;
        matvec(p,p+3*w*(size_t)w,norm,qkv,w,3*w); p+=3*w*(size_t)w+3*w;
        float *keys=m->keys+(size_t)b*m->context*w;
        float *values=m->values+(size_t)b*m->context*w;
        memcpy(keys+(size_t)pos*w,qkv+w,w*sizeof(float));
        memcpy(values+(size_t)pos*w,qkv+2*w,w*sizeof(float));
        for (int h=0; h<m->heads; ++h) {
            int from=h*hw;
            float peak=-INFINITY;
            for (int t=0;t<=pos;++t) {
                scores[t]=scale*dot(qkv+from,keys+(size_t)t*w+from,hw);
                if (scores[t]>peak) peak=scores[t];
            }
            float total=0.f;
            for (int t=0;t<=pos;++t) { scores[t]=expf(scores[t]-peak); total+=scores[t]; }
            memset(av+from,0,hw*sizeof(float));
            for (int t=0;t<=pos;++t) {
                const float *v=values+(size_t)t*w+from;
                float probability=scores[t]/total;
                for (int i=0;i<hw;++i) av[from+i]+=probability*v[i];
            }
        }
        matvec(p,p+w*(size_t)w,av,delta,w,w); p+=w*(size_t)w+w;
        for (int i=0;i<w;++i) x[i]+=delta[i];
        normalize(x,norm,p,p+w,w); p+=2*w;
        matvec(p,p+4*w*(size_t)w,norm,mlp,w,4*w); p+=4*w*(size_t)w+4*w;
        for (int i=0;i<4*w;++i) {
            float y=mlp[i];
            mlp[i]=0.5f*y*(1.f+tanhf(0.7978845608028654f*(y+0.044715f*y*y*y)));
        }
        matvec(p,p+4*w*(size_t)w,mlp,delta,4*w,w); p+=4*w*(size_t)w+w;
        for (int i=0;i<w;++i) x[i]+=delta[i];
    }
    if (logits) {
        normalize(x,norm,p,p+w,w);
        matvec(m->weights,NULL,norm,logits,w,m->vocab);
    }
    return 0;
}
