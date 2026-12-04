
/* ---- minimal C interface for tep_closed.py (ctypes) ---- */
int te_size(void){ return (int)sizeof(struct stModelData); }

/* Initialise model data and the default Mode 1 state x (50); seed > 0 sets the random seeds. */
void te_init(void *md, double *x, double seed){
  integer nn = 50; doublereal t = 0., dx[50], ms = 0.;
  doublereal s = seed;
  memset(md, 0, sizeof(struct stModelData));
  teinit(md, &nn, &t, x, dx, seed > 0 ? &s : NULL, &ms);
  ((struct stModelData *)md)->dvec_.idv[28] = 0.;
  ((struct stModelData *)md)->code_sd = 0.;
}

static void set_inputs(struct stModelData *m, const double *xmv, const double *idv){
  int i;
  for (i = 0; i < 12; i++) m->pv_.xmv[i] = xmv[i];
  for (i = 0; i < 28; i++) m->dvec_.idv[i] = (float)(idv[i] >= 0.5);
}

/* Derivatives dx at time t (h). */
void te_deriv(void *md, double t, double *x, const double *xmv, const double *idv, double *dx){
  integer nn = 50; doublereal tt = t;
  set_inputs(md, xmv, idv);
  tefunc(md, &nn, &tt, x, dx, 2);
}

/* Measurements xmeas (41) at time t (h), with noise and analyser sampling; returns the shutdown code (0 = running). */
double te_output(void *md, double t, double *x, const double *xmv, const double *idv, double *xmeas){
  integer nn = 50; doublereal tt = t, dx[50]; int i;
  struct stModelData *m = md;
  set_inputs(m, xmv, idv);
  tefunc(md, &nn, &tt, x, dx, 1);
  for (i = 0; i < 41; i++) xmeas[i] = m->pv_.xmeas[i];
  return m->dvec_.idv[28];
}
