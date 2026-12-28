#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__attribute__((intel_reqd_sub_group_size(16))) __kernel void r_16_512_4_16_16_28220if20282828r52A128293C28r22A42Br42B12929262828r22A42Br42B2D255293C28r52A1282B12829292920else20029_4(__global half* data0_32768, __global half* data1_67108864) {
  half buf0[1];
  half buf1[1];
  __attribute__ ((aligned (16))) __local half buf2[64];
  int gidx0 = get_group_id(0); /* 512 */
  int gidx1 = get_group_id(1); /* 16 */
  int lidx0 = get_local_id(0); /* 16 */
  int lidx1 = get_local_id(1); /* 4 */
  int alu0 = ((gidx0<<2)+lidx1);
  *(buf0+0) = ((half)(-INFINITY));
  for (int Lidx5 = 0; Lidx5 < 16; Lidx5++) {
    int alu2 = (Lidx5<<7);
    int alu3 = (((alu2<(alu0+1))&((alu0+-255)<(alu2+128)))?2:0);
    for (int Lidx6 = 0; Lidx6 < alu3; Lidx6++) {
      half4 val0 = as_half4(intel_sub_group_block_read_us4((const __global ushort*)(data1_67108864+(alu2+(Lidx6<<6)+(gidx0<<13)+(lidx1<<11)+(gidx1<<22)))));
      half val1 = (*(buf0+0));
      half alu4 = ((val0.x<val0.y)?val0.y:val0.x);
      half alu5 = ((alu4<val0.z)?val0.z:alu4);
      half alu6 = ((alu5<val0.w)?val0.w:alu5);
      half alu7 = ((val1<alu6)?alu6:val1);
      *(buf0+0) = alu7;
    }
  }
  int alu11 = (lidx1<<4);
  *(buf2+(alu11+lidx0)) = (*(buf0+0));
  barrier(CLK_LOCAL_MEM_FENCE);
  *(buf1+0) = ((half)(-INFINITY));
  for (int Lidx99 = 0; Lidx99 < 16; Lidx99++) {
    half val2 = (*(buf1+0));
    half val3 = (*(buf2+(alu11+Lidx99)));
    half alu15 = ((val2<val3)?val3:val2);
    *(buf1+0) = alu15;
  }
  if ((lidx0==0)) {
    *(data0_32768+(alu0+(gidx1<<11))) = (-(*(buf1+0)));
  }
}