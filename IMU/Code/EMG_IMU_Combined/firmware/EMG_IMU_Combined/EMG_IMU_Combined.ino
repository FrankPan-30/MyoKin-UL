#include <Arduino.h>
#include <SPI.h>
#include "BleAcquisition.h"
#include "IMUConcurrent.h"

// Six-channel bench acquisition only; not a validated human interface.
// CH7..8 are powered down. RLD and lead-off excitation remain disabled.
// ADS1298 V1.3: SCLK12 DIN11 DOUT13 CS10 DRDY9 START8 RESET7.
// Known wiring and nominal conversion constants: TI SBAS459K.
constexpr int PIN_SCLK=12, PIN_MOSI=11, PIN_MISO=13, PIN_CS=10;
constexpr int PIN_DRDY=9, PIN_START=8, PIN_RESET=7;
constexpr uint32_t RATE=1000; // Six ASCII channels plus IMUs fit UART921600.
constexpr uint8_t CHANNELS=6;
constexpr uint8_t BLOCK=10;
SPISettings settings(1000000,MSBFIRST,SPI_MODE1);
volatile uint32_t drdyEdges=0, drdyTime=0;
uint32_t handledEdges=0, captured=0, missed=0, badStatus=0;
uint32_t blockSequence=0, droppedSamples=0, lastSummary=0, lastError=0;
uint32_t firstEdge=0, firstUs=0, lastUs=0, previousEdge=0;
int32_t samples[BLOCK][CHANNELS];
uint8_t sampleCount=0;
bool running=false;
char currentMode='T';
const char *errorText="Not initialized";

void ARDUINO_ISR_ATTR onReady(){drdyTime=micros();++drdyEdges;}
void selectChip(){SPI.beginTransaction(settings);digitalWrite(PIN_CS,LOW);delayMicroseconds(3);}
void releaseChip(){delayMicroseconds(3);digitalWrite(PIN_CS,HIGH);SPI.endTransaction();delayMicroseconds(3);}
void command(uint8_t v){selectChip();SPI.transfer(v);releaseChip();delayMicroseconds(5);}
uint8_t readRegister(uint8_t reg){
  selectChip();SPI.transfer(0x20|reg);delayMicroseconds(3);SPI.transfer(0);delayMicroseconds(3);
  uint8_t v=SPI.transfer(0);releaseChip();return v;
}
void writeRegister(uint8_t reg,uint8_t value){
  selectChip();SPI.transfer(0x40|reg);delayMicroseconds(3);SPI.transfer(0);delayMicroseconds(3);
  SPI.transfer(value);releaseChip();
}
bool writeVerify(uint8_t reg,uint8_t value,uint8_t mask=0xFF){
  writeRegister(reg,value);uint8_t actual=readRegister(reg);
  bool ok=(actual&mask)==(value&mask);
  Serial.printf("# REG 0x%02X wrote=0x%02X read=0x%02X %s\n",reg,value,actual,ok?"OK":"FAIL");return ok;
}
void flushBlock(){
  if(!sampleCount)return;
  const uint32_t sequence=blockSequence++;
  bleEmg(sequence,firstEdge,firstUs,lastUs,currentMode,sampleCount,samples);
  char line[768];
  int used=snprintf(line,sizeof(line),"E,%lu,%lu,%lu,%lu,%c,63,%u",(unsigned long)sequence,
    (unsigned long)firstEdge,(unsigned long)firstUs,(unsigned long)lastUs,currentMode,sampleCount);
  for(uint8_t i=0;i<sampleCount;++i)for(uint8_t ch=0;ch<CHANNELS;++ch)
    used+=snprintf(line+used,sizeof(line)-used,",%ld",(long)samples[i][ch]);
  line[used++]='\n';
  // Never block the ADC on a slow/disconnected host; account for any loss.
  if(Serial.availableForWrite()>=used)Serial.write((const uint8_t*)line,used);
  else droppedSamples+=sampleCount;
  sampleCount=0;
}
void setMode(char mode){
  running=false;digitalWrite(PIN_START,LOW);command(0x11);delay(5);flushBlock();
  uint8_t ch=mode=='E'?0x00:(mode=='N'?0x01:0x05); // gain 6
  bool ok=writeVerify(0x01,0x85); // HR 1 kSPS, nominal internal clock
  ok &= writeVerify(0x02,0x10);
  ok &= writeVerify(0x03,0xC0,0xFE); // internal reference, RLD off
  for(uint8_t reg=0x05;reg<=0x0A;++reg)ok &= writeVerify(reg,ch);
  for(uint8_t reg=0x0B;reg<=0x0C;++reg)ok &= writeVerify(reg,0x81); // CH7/8 powered down
  for(uint8_t reg=0x0D;reg<=0x10;++reg)ok &= writeVerify(reg,0x00);
  if(!ok){errorText="Register readback failed";return;}
  // ADC reference settling must not pause the independent IMU stream.
  uint32_t settling=millis();
  while(millis()-settling<1000){serviceIMUOutput();delay(1);}
  currentMode=mode;captured=0;missed=0;badStatus=0;droppedSamples=0;previousEdge=0;
  noInterrupts();drdyEdges=0;drdyTime=0;interrupts();handledEdges=0;
  Serial.printf("# MODE %c READY; adc_sps=%lu; active_mask=63; gain=6; ref=2.4; rld=OFF; BENCH_ONLY\n",mode,(unsigned long)RATE);
  char bleMode[160];snprintf(bleMode,sizeof(bleMode),"# MODE %c READY; adc_sps=1000; active_mask=63; rld=OFF; BENCH_ONLY\n",mode);bleText(bleMode);
  Serial.println("# E,block_seq,first_adc_index,first_drdy_us,last_drdy_us,mode,active_mask,count,sample-major CH1..CH6 counts...");
  Serial.flush();command(0x10);digitalWrite(PIN_START,HIGH);running=true;lastSummary=millis();lastError=millis();
}
void initializeDevice(){
  digitalWrite(PIN_START,LOW);digitalWrite(PIN_CS,HIGH);digitalWrite(PIN_RESET,HIGH);delay(1000);
  digitalWrite(PIN_RESET,LOW);delay(2);digitalWrite(PIN_RESET,HIGH);delay(200);command(0x11);command(0x0A);
  uint8_t id=0;bool stable=true;
  for(int i=0;i<5;++i){uint8_t v=readRegister(0);Serial.printf("# ID[%d]=0x%02X\n",i,v);if(i&&v!=id)stable=false;id=v;delay(10);}
  if(!stable||(id!=0x92&&id!=0xD2)){errorText="No stable ADS1298 ID; check power and SPI wiring";return;}
  setMode('T');
}
int32_t decode24(const uint8_t *b){
  uint32_t v=(uint32_t(b[0])<<16)|(uint32_t(b[1])<<8)|b[2];if(v&0x800000)v|=0xFF000000;return int32_t(v);
}
void setup(){
  Serial.setTxBufferSize(8192);Serial.begin(921600);delay(1200);
  pinMode(PIN_CS,OUTPUT);digitalWrite(PIN_CS,HIGH);pinMode(PIN_START,OUTPUT);digitalWrite(PIN_START,LOW);
  pinMode(PIN_RESET,OUTPUT);digitalWrite(PIN_RESET,HIGH);pinMode(PIN_DRDY,INPUT);
  SPI.begin(PIN_SCLK,PIN_MISO,PIN_MOSI,PIN_CS);attachInterrupt(digitalPinToInterrupt(PIN_DRDY),onReady,FALLING);
  Serial.println("# BME3201_EMG_IMU_V3; CH1..6 1kSPS + 3 IMUs 100Hz; UART921600 + BLE/v1; BENCH_ONLY");
  Serial.println("# Commands: R=reboot, D=read-only IMU probe, C=rebuild IMU buses, L=bus0 50kHz, F=bus0 100kHz, T=internal test, N=input short, E=external six-channel bench input");
  initializeBLE();initializeIMUs();initializeDevice();startIMUAcquisition();
}
void loop(){
  char bleCommand;
  while(bleNextCommand(bleCommand)){
    if(bleCommand=='S'){bleStartSession(currentMode);printIMUStats();}
    else if(bleCommand=='T'||bleCommand=='N'||bleCommand=='E')setMode(bleCommand);
  }
  while(Serial.available()){
    char c=Serial.read();if(c=='R')ESP.restart();else if(c=='D')requestIMUProbe();
    else if(c=='C'||c=='L'||c=='F'){
      if(currentMode=='E')Serial.println("# IMU_MAINTENANCE REJECTED EXTERNAL_MODE");
      else requestIMUMaintenance(c=='L'?50000:c=='F'?100000:0);
    }else if(c=='T'||c=='N'||c=='E')setMode(c);
  }
  if(!running){serviceIMUOutput();if(millis()-lastError>2000){lastError=millis();Serial.printf("# ERROR %s\n",errorText);}delay(1);return;}
  uint32_t edges,t;noInterrupts();edges=drdyEdges;t=drdyTime;interrupts();
  if(edges==handledEdges){serviceIMUOutput();delayMicroseconds(15);return;}
  if(edges-handledEdges>1)missed+=edges-handledEdges-1;
  handledEdges=edges;lastError=millis();
  uint8_t b[27];selectChip();SPI.transferBytes(nullptr,b,sizeof(b));releaseChip();
  if((b[0]&0xF0)!=0xC0){++badStatus;flushBlock();return;}
  ++captured;if(captured<=8)return;
  if(sampleCount&&edges-previousEdge!=1)flushBlock();
  if(!sampleCount){firstEdge=edges;firstUs=t;}
  for(uint8_t ch=0;ch<CHANNELS;++ch)samples[sampleCount][ch]=decode24(b+3+3*ch);
  ++sampleCount;lastUs=t;previousEdge=edges;
  if(sampleCount==BLOCK)flushBlock();
  if(millis()-lastSummary>=2000){
    Serial.printf("# STATS mode=%c adc=%lu missed=%lu bad_status=%lu dropped=%lu\n",currentMode,(unsigned long)captured,
      (unsigned long)missed,(unsigned long)badStatus,(unsigned long)droppedSamples);printIMUStats();printBLEStats();lastSummary=millis();
  }
}
