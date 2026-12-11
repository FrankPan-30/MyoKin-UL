#pragma once
#include <stdint.h>
#include <stddef.h>

// BME3201 BLE/v1. Little-endian, explicit fields (never packed C struct ABI).
namespace BleWire {
constexpr uint16_t HEADER=14, MAX_BODY=510;
constexpr uint8_t EMG=1, IMU=2, TEXT=3;
inline void u16(uint8_t *p,uint16_t v){p[0]=v;p[1]=v>>8;}
inline void u32(uint8_t *p,uint32_t v){for(int i=0;i<4;++i)p[i]=v>>(8*i);}
inline void i24(uint8_t *p,int32_t v){for(int i=0;i<3;++i)p[i]=uint32_t(v)>>(8*i);}
inline uint16_t crc(const uint8_t *p,size_t n){
  uint16_t c=0xFFFF;
  while(n--){c^=uint16_t(*p++)<<8;for(int i=0;i<8;++i)c=(c&0x8000)?(c<<1)^0x1021:c<<1;}
  return c;
}
inline void header(uint8_t *p,uint8_t type,uint32_t boot,uint16_t seq,uint16_t length,uint16_t offset){
  p[0]=0xB3;p[1]=1;p[2]=type;p[3]=0;u32(p+4,boot);u16(p+8,seq);u16(p+10,length);u16(p+12,offset);
}
}
