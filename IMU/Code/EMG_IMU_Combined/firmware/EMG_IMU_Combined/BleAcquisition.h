#pragma once
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLE2902.h>
#include <esp_system.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <freertos/task.h>
#include <atomic>
#include <algorithm>
#include <cmath>
#include "BleWire.h"

static constexpr const char *BLE_SERVICE="b3e32010-7e2b-4fea-9732-5b084195c86f";
static constexpr const char *BLE_TX="b3e32011-7e2b-4fea-9732-5b084195c86f";
static constexpr const char *BLE_RX="b3e32012-7e2b-4fea-9732-5b084195c86f";
static constexpr const char *BLE_INFO="b3e32013-7e2b-4fea-9732-5b084195c86f";
struct BleMessage {uint32_t epoch;uint16_t seq,length;uint8_t type,data[512];};
struct BleCommand {uint32_t epoch;char value;};
static BLEServer *bleServer=nullptr;
static BLECharacteristic *bleTx=nullptr,*bleInfo=nullptr;
static BLE2902 *bleSubscription=nullptr;
static QueueHandle_t bleQueue=nullptr,bleCommands=nullptr;
static std::atomic<bool> bleConnected{false},bleStreaming{false},bleNotifyOK{false};
// Shared with the I2C task: a new BLE session must not start midway through
// explicit USB maintenance without seeing its acquisition boundary.
static std::atomic<bool> imuMaintenanceBusy{false};
static std::atomic<bool> bleSubscribed{false};
static std::atomic<uint16_t> bleConnection{0xFFFF};
static std::atomic<uint32_t> bleEpoch{0},bleDropped{0},bleNotifyFailed{0},bleSent{0};
static uint32_t bleBoot=0;
static uint16_t bleSequence=0;
static char bleName[24];
static bool bleReady(){
#if defined(CONFIG_BLUEDROID_ENABLED)
  return bleConnected&&bleSubscription&&bleSubscription->getNotifications();
#else
  return bleConnected&&bleSubscribed;
#endif
}
static uint16_t bleMtu(){return bleConnected?bleServer->getPeerMTU(bleConnection):23;}
static void bleEnqueue(uint8_t type,const uint8_t *data,uint16_t length,bool control=false){
  if(!bleQueue||!bleReady()||(!control&&!bleStreaming)||length>BleWire::MAX_BODY)return;
  BleMessage m{};m.epoch=bleEpoch;m.seq=bleSequence++;m.type=type;m.length=length+2;
  memcpy(m.data,data,length);BleWire::u16(m.data+length,BleWire::crc(data,length));
  if(xQueueSend(bleQueue,&m,0)!=pdTRUE)++bleDropped;
}
static void bleText(const char *text,bool control=false){bleEnqueue(BleWire::TEXT,reinterpret_cast<const uint8_t*>(text),strlen(text),control);}
class BleTxCallbacks:public BLECharacteristicCallbacks{
  void onStatus(BLECharacteristic*,Status status,uint32_t)override{bleNotifyOK=(status==SUCCESS_NOTIFY);}
#if defined(CONFIG_NIMBLE_ENABLED)
  void onSubscribe(BLECharacteristic*,ble_gap_conn_desc *p,uint16_t value)override{
    if(p->conn_handle!=bleConnection)return;
    bleSubscribed=(value&1)!=0;
    if(!bleSubscribed){bleStreaming=false;++bleEpoch;}
  }
#endif
};
class BleServerEvents:public BLEServerCallbacks{
#if defined(CONFIG_BLUEDROID_ENABLED)
  void onConnect(BLEServer *server,esp_ble_gatts_cb_param_t *p)override{
    if(bleConnected||imuMaintenanceBusy){server->disconnect(p->connect.conn_id);return;}
    ++bleEpoch;bleStreaming=false;bleSubscribed=false;bleConnection=p->connect.conn_id;bleConnected=true;
    server->requestConnParams(p->connect.remote_bda,6,12,0,400);
    esp_ble_gap_set_pkt_data_len(p->connect.remote_bda,251);
  }
  void onDisconnect(BLEServer*,esp_ble_gatts_cb_param_t *p)override{
    if(p->disconnect.conn_id!=bleConnection){if(!bleConnected)BLEDevice::startAdvertising();return;}
    bleConnected=false;bleStreaming=false;bleSubscribed=false;bleConnection=0xFFFF;++bleEpoch;BLEDevice::startAdvertising();
  }
#else
  void onConnect(BLEServer *server,ble_gap_conn_desc *p)override{
    if(bleConnected||imuMaintenanceBusy){server->disconnect(p->conn_handle);return;}
    ++bleEpoch;bleStreaming=false;bleSubscribed=false;bleConnection=p->conn_handle;bleConnected=true;
    server->requestConnParams(p->conn_handle,6,12,0,400);
    ble_gap_set_data_len(p->conn_handle,251,2120);
  }
  void onDisconnect(BLEServer*,ble_gap_conn_desc *p)override{
    if(p->conn_handle!=bleConnection){if(!bleConnected)BLEDevice::startAdvertising();return;}
    bleConnected=false;bleStreaming=false;bleSubscribed=false;bleConnection=0xFFFF;++bleEpoch;BLEDevice::startAdvertising();
  }
#endif
};
class BleControl:public BLECharacteristicCallbacks{
  void onWrite(BLECharacteristic *c)override{
    String value=c->getValue();
    if(value.length()==1&&(value[0]=='S'||value[0]=='T'||value[0]=='N'||value[0]=='E')){
      BleCommand command{bleEpoch.load(),value[0]};if(bleCommands&&bleConnected)xQueueSend(bleCommands,&command,0);
    }
  }
};
static void bleSender(void*){
  BleMessage m,carry;bool hasCarry=false;
  for(;;){
    if(hasCarry){m=carry;hasCarry=false;}
    else if(xQueueReceive(bleQueue,&m,portMAX_DELAY)!=pdTRUE)continue;
    if(!bleReady()||m.epoch!=bleEpoch)continue;
    // Pack native records for up to 20 ms. Two EMG blocks + two IMU
    // frames use 3 notifications at MTU >=185 instead of 4--6. No resampling.
    uint8_t records=1;
    if(m.type!=BleWire::TEXT){
      uint8_t bundle[512];uint16_t used=0;uint32_t until=xTaskGetTickCount()+pdMS_TO_TICKS(20);
      for(;;){
        bundle[used++]=m.type;BleWire::u16(bundle+used,m.length-2);used+=2;
        memcpy(bundle+used,m.data,m.length-2);used+=m.length-2;
        TickType_t now=xTaskGetTickCount();
        if(int32_t(until-now)<=0)break;
        BleMessage next;
        if(xQueueReceive(bleQueue,&next,until-now)!=pdTRUE)break;
        if(next.epoch!=m.epoch||next.type==BleWire::TEXT||used+next.length+1>BleWire::MAX_BODY){carry=next;hasCarry=true;break;}
        // Sequence is transport-only; each native record retains its own index/time.
        memcpy(m.data,next.data,next.length);m.length=next.length;m.type=next.type;++records;
      }
      m.type=4;m.length=used+2;memcpy(m.data,bundle,used);BleWire::u16(m.data+used,BleWire::crc(bundle,used));
    }
    bool success=true;
    for(uint16_t offset=0;offset<m.length;){
      if(!bleReady()||m.epoch!=bleEpoch){success=false;break;}
      uint16_t mtu=bleMtu(),capacity=mtu>BleWire::HEADER+3?mtu-3-BleWire::HEADER:0;
      if(!capacity){success=false;break;}
      uint16_t count=std::min<uint16_t>(std::min<uint16_t>(capacity,230),m.length-offset);
      uint8_t packet[244]; // local MTU is capped at 247
      BleWire::header(packet,m.type,bleBoot,m.seq,m.length,offset);memcpy(packet+BleWire::HEADER,m.data+offset,count);
      uint32_t start=millis();
      do{
        bleNotifyOK=false;bleTx->setValue(packet,BleWire::HEADER+count);bleTx->notify();
        if(bleNotifyOK)break;
        vTaskDelay(pdMS_TO_TICKS(2));
      }while(bleReady()&&m.epoch==bleEpoch&&millis()-start<30);
      if(!bleNotifyOK){++bleNotifyFailed;success=false;break;}
      offset+=count;
    }
    if(success)++bleSent;else bleDropped+=records;
    taskYIELD();
  }
}
static void initializeBLE(){
  bleBoot=esp_random();snprintf(bleName,sizeof(bleName),"BME3201-%06lX",(unsigned long)(ESP.getEfuseMac()&0xFFFFFF));
  bleQueue=xQueueCreate(64,sizeof(BleMessage));bleCommands=xQueueCreate(8,sizeof(BleCommand));
  if(!bleQueue||!bleCommands){Serial.println("# BLE_ERROR queue allocation");return;}
  if(!BLEDevice::init(bleName)){Serial.println("# BLE_ERROR initialization");return;}
  BLEDevice::setMTU(247);
  bleServer=BLEDevice::createServer();bleServer->setCallbacks(new BleServerEvents());
  BLEService *service=bleServer->createService(BLE_SERVICE);
  bleTx=service->createCharacteristic(BLE_TX,BLECharacteristic::PROPERTY_NOTIFY);
#if defined(CONFIG_BLUEDROID_ENABLED)
  bleSubscription=new BLE2902();bleTx->addDescriptor(bleSubscription);
#endif
  bleTx->setCallbacks(new BleTxCallbacks());
  BLECharacteristic *rx=service->createCharacteristic(BLE_RX,BLECharacteristic::PROPERTY_WRITE);rx->setCallbacks(new BleControl());
  bleInfo=service->createCharacteristic(BLE_INFO,BLECharacteristic::PROPERTY_READ);
  bleInfo->setValue("BME3201 BLE/v1; emg=1000x6; imu=100x3; MIN_MTU=185; BENCH_ONLY");
  service->start();
  BLEAdvertising *adv=BLEDevice::getAdvertising();adv->addServiceUUID(BLE_SERVICE);adv->setScanResponse(true);adv->setMinPreferred(6);adv->setMaxPreferred(12);adv->start();
  if(xTaskCreatePinnedToCore(bleSender,"BleSender",6144,nullptr,1,nullptr,0)!=pdPASS)Serial.println("# BLE_ERROR sender task");
  Serial.printf("# BLE_READY name=%s protocol=bme3201-ble/v1 boot=%lu; min_mtu=185\n",bleName,(unsigned long)bleBoot);
}
static bool bleNextCommand(char &c){
  BleCommand command;
  while(bleCommands&&xQueueReceive(bleCommands,&command,0)==pdTRUE)if(command.epoch==bleEpoch&&bleConnected){c=command.value;return true;}
  return false;
}
static void bleStartSession(char mode){
  if(!bleReady())return;
  if(imuMaintenanceBusy){bleText("# BLE_ERROR IMU maintenance in progress; reconnect after completion\n",true);return;}
  char line[256];
  if(bleMtu()<185){snprintf(line,sizeof(line),"# BLE_ERROR negotiated MTU %u < 185; use USB or a compatible BLE adapter\n",bleMtu());bleText(line,true);return;}
#if defined(CONFIG_NIMBLE_ENABLED)
  // Retry after service discovery; the initial onConnect request can be busy.
  bleServer->requestConnParams(bleConnection,6,12,0,400);
#endif
  bleStreaming=true;
  snprintf(line,sizeof(line),"# BLE_SESSION boot=%lu mtu=%u protocol=1 emg_sps=1000 imu_hz=100 mode=%c BENCH_ONLY\n",(unsigned long)bleBoot,bleMtu(),mode);bleText(line,true);
}
static void bleEmg(uint32_t block,uint32_t index,uint32_t first,uint32_t last,char mode,uint8_t count,const int32_t data[][6]){
  uint8_t b[199];BleWire::u32(b,block);BleWire::u32(b+4,index);BleWire::u32(b+8,first);BleWire::u32(b+12,last);
  b[16]=mode;b[17]=63;b[18]=count;uint16_t used=19;
  for(uint8_t i=0;i<count;++i)for(uint8_t ch=0;ch<6;++ch){BleWire::i24(b+used,data[i][ch]);used+=3;}
  bleEnqueue(BleWire::EMG,b,used);
}
static void bleImu(uint32_t sequence,uint32_t start,uint8_t mask,const float *values){
  uint8_t b[45];BleWire::u32(b,sequence);BleWire::u32(b+4,start);b[8]=mask;
  for(int i=0;i<18;++i){int16_t raw=(mask&(1<<(i/6)))?int16_t(lroundf(values[i]*(i%6<3?16384.0f:65.5f))):0;BleWire::u16(b+9+2*i,uint16_t(raw));}
  bleEnqueue(BleWire::IMU,b,sizeof(b));
}
static void printBLEStats(){
  char line[192];snprintf(line,sizeof(line),"# BLE_STATS connected=%u streaming=%u mtu=%u queued=%u dropped=%lu notify_failed=%lu sent=%lu\n",unsigned(bleConnected),unsigned(bleStreaming),bleMtu(),bleQueue?unsigned(uxQueueMessagesWaiting(bleQueue)):0,(unsigned long)bleDropped,(unsigned long)bleNotifyFailed,(unsigned long)bleSent);
  Serial.print(line);bleText(line);
}
