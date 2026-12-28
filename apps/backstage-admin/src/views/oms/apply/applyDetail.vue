<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { getReturnApplyByIdAPI, returnApplyUpdateStatusAPI } from '@/apis/returnApply'
import { getCompanyAddressListAPI } from '@/apis/companyAddress'
import { formatDateTime } from '@/utils/datetime'
import type { OmsOrderReturnApply, OmsUpdateStatusParam } from '@/types/returnApply'
import type { OmsCompanyAddress } from '@/types/companyAddress'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const defaultUpdateStatusParam = {
  id: 0,
  companyAddressId: 0,
  handleMan: 'admin',
  handleNote: '',
  receiveMan: 'admin',
  receiveNote: '',
  returnAmount: 0,
  status: 0
}

const route = useRoute()
const router = useRouter()

const id = ref()
const orderReturnApply = ref({} as OmsOrderReturnApply)
const proofPics = ref<string[]>([])
const productList = ref()
const companyAddressList = ref<OmsCompanyAddress[]>([])
const updateStatusParam = ref<OmsUpdateStatusParam>(Object.assign({}, defaultUpdateStatusParam))
const getDetail = async () => {
  const res = await getReturnApplyByIdAPI(id.value)
  orderReturnApply.value = res.data
  productList.value = []
  productList.value.push(orderReturnApply.value)
  if (orderReturnApply.value.proofPics) {
    proofPics.value = orderReturnApply.value.proofPics.split(",")
  }
  if (orderReturnApply.value.status === 1 || orderReturnApply.value.status === 2) {
    updateStatusParam.value.returnAmount = orderReturnApply.value.returnAmount
    updateStatusParam.value.companyAddressId = orderReturnApply.value.companyAddressId
  }
}
const getCompanyAddressList = async () => {
  const res = await getCompanyAddressListAPI()
  companyAddressList.value = res.data
  const defaultAddress = companyAddressList.value.find(item => item.receiveStatus === 1)
  if (defaultAddress) {
    updateStatusParam.value.companyAddressId = defaultAddress.id!
  }
}

onMounted(() => {
  id.value = route.query.id
  getDetail()
  getCompanyAddressList()
})

const totalAmount = computed(() => {
  if (orderReturnApply.value != null) {
    return orderReturnApply.value.productRealPrice * orderReturnApply.value.productCount
  } else {
    return 0
  }
})

const currentAddress = computed(() => {
  const idValue = updateStatusParam.value.companyAddressId
  if (!companyAddressList.value) return undefined
  return companyAddressList.value.find(item => item.id === idValue)
})

const formatStatus = (status: number) => {
  if (status === 0) {
    return "待处理"
  } else if (status === 1) {
    return "退货中"
  } else if (status === 2) {
    return "已完成"
  } else {
    return "已拒绝"
  }
}

const formatRegion = (address: OmsCompanyAddress | undefined) => {
  if (!address) return ''
  let str = address.province
  if (address.city) {
    str += "  " + address.city
  }
  str += "  " + address.region
  return str
}

const handleViewOrder = () => {
  router.push({ path: '/oms/orderDetail', query: { id: orderReturnApply.value.orderId } })
}

const handleUpdateStatus = async (status: number) => {
  updateStatusParam.value.status = status
  await ElMessageBox.confirm(t('dialog.confirmAction'), t('dialog.title'), {
    confirmButtonText: t('common.confirm'),
    cancelButtonText: t('common.cancel'),
    type: 'warning'
  })
  await returnApplyUpdateStatusAPI(id.value, updateStatusParam.value)
  ElMessage({
    type: 'success',
    message: '操作成功!',
    duration: 1000
  })
  router.back()
}

</script>

<template>
  <div class="detail-container">
    <el-card shadow="never">
      <span class="font-title-medium">{{ t('oms.returnProducts') }}</span>
      <el-table border class="standard-margin" ref="productTable" :data="productList">
        <el-table-column :label="t('product.productImage')" width="160" align="center">
          <template #default="scope">
            <img style="height:80px" :src="scope.row.productPic" :alt="scope.row.productName || t('imageAlt.productImage')">
          </template>
        </el-table-column>
        <el-table-column label="商品名称" align="center">
          <template #default="scope">
            <span class="font-small">{{ scope.row.productName }}</span><br>
            <span class="font-small">{{ t('product.brand') }}{{ scope.row.productBrand }}</span>
          </template>
        </el-table-column>
        <el-table-column label="价格/货号" width="180" align="center">
          <template #default="scope">
            <span class="font-small">{{ t('oms.price') }}{{ scope.row.productRealPrice }}</span><br>
            <span class="font-small">{{ t('oms.skuNo') }}{{ scope.row.productId }}</span>
          </template>
        </el-table-column>
        <el-table-column label="属性" width="180" align="center">
          <template #default="scope">{{ scope.row.productAttr }}</template>
        </el-table-column>
        <el-table-column label="数量" width="100" align="center">
          <template #default="scope">{{ scope.row.productCount }}</template>
        </el-table-column>
        <el-table-column label="小计" width="100" align="center">
          <template>￥{{ totalAmount }}</template>
        </el-table-column>
      </el-table>
      <div style="float:right;margin-top:15px;margin-bottom:15px">
        <span class="font-title-medium">合计：</span>
        <span class="font-title-medium color-danger">￥{{ totalAmount }}</span>
      </div>
    </el-card>
    <el-card shadow="never" class="standard-margin">
      <span class="font-title-medium">服务单信息</span>
      <div class="form-container-border">
        <el-row>
          <el-col :xs="24" :sm="6" :md="6" class="form-border form-left-bg font-small">服务单号</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">{{ orderReturnApply.id }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">申请状态</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">{{ formatStatus(orderReturnApply.status) }}</el-col>
        </el-row>
        <el-row>
          <el-col :xs="24" :sm="6" :md="6" class="form-border form-left-bg font-small" style="height:50px;line-height:30px">订单编号
          </el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18" style="height:50px">
            {{ orderReturnApply.orderSn }}
            <el-button type="text" size="small" @click="handleViewOrder">查看</el-button>
          </el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">申请时间</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">{{ formatDateTime(orderReturnApply.createTime) }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">用户账号</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">{{ orderReturnApply.memberUsername }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">联系人</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">{{ orderReturnApply.returnName }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">联系电话</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">{{ orderReturnApply.returnPhone }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">退货原因</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">{{ orderReturnApply.reason }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">问题描述</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">{{ orderReturnApply.description }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6" style="height:100px;line-height:80px">凭证图片
          </el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18" style="height:100px">
            <img v-for="(item, index) in proofPics" style="width:80px;height:80px" :src="item" :key="item" :alt="`${t('imageAlt.proofImage')} ${index + 1}`">
          </el-col>
        </el-row>
      </div>
      <div class="form-container-border">
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">订单金额</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">￥{{ totalAmount }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6" style="height:52px;line-height:32px">确认退款金额
          </el-col>
          <el-col class="form-border font-small" style="height:52px"  :xs="24" :sm="18" :span="18">
            ￥
            <el-input size="small" v-model="updateStatusParam.returnAmount" :disabled="orderReturnApply.status !== 0"
              style="width:200px;margin-left: 10px"></el-input>
          </el-col>
        </el-row>
        <div v-show="orderReturnApply.status !== 3">
          <el-row>
            <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6" style="height:52px;line-height:32px">选择收货点
            </el-col>
            <el-col class="form-border font-small" style="height:52px"  :xs="24" :sm="18" :span="18">
              <el-select size="small" style="width:200px" :disabled="orderReturnApply.status !== 0"
                v-model="updateStatusParam.companyAddressId">
                <el-option v-for="address in companyAddressList" :key="address.id" :value="address.id!"
                  :label="address.addressName">
                </el-option>
              </el-select>
            </el-col>
          </el-row>
          <el-row>
            <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">收货人姓名</el-col>
            <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">{{ currentAddress?.name }}</el-col>
          </el-row>
          <el-row>
            <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">所在区域</el-col>
            <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">{{ formatRegion(currentAddress)
              }}</el-col>
          </el-row>
          <el-row>
            <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">详细地址</el-col>
            <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">{{ currentAddress?.detailAddress }}</el-col>
          </el-row>
          <el-row>
            <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">联系电话</el-col>
            <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">{{ currentAddress?.phone }}</el-col>
          </el-row>
        </div>
      </div>
      <div class="form-container-border" v-show="orderReturnApply.status !== 0">
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">处理人员</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">{{ orderReturnApply.handleMan }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">处理时间</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">{{ formatDateTime(orderReturnApply.handleTime) }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">处理备注</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">{{ orderReturnApply.handleNote }}</el-col>
        </el-row>
      </div>
      <div class="form-container-border" v-show="orderReturnApply.status === 2">
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">收货人员</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">{{ orderReturnApply.receiveMan }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">收货时间</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">{{ formatDateTime(orderReturnApply.receiveTime) }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">收货备注</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">{{ orderReturnApply.receiveNote }}</el-col>
        </el-row>
      </div>
      <div class="form-container-border" v-show="orderReturnApply.status === 0">
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6"
            style="height:52px;line-height:32px">处理备注</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">
            <el-input size="small" v-model="updateStatusParam.handleNote"
              style="width:200px;margin-left: 10px"></el-input>
          </el-col>
        </el-row>
      </div>
      <div class="form-container-border" v-show="orderReturnApply.status === 1">
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6"
            style="height:52px;line-height:32px">收货备注</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18"  :xs="24" :sm="18" :span="18">
            <el-input size="small" v-model="updateStatusParam.receiveNote"
              style="width:200px;margin-left: 10px"></el-input>
          </el-col>
        </el-row>
      </div>
      <div style="margin-top:15px;text-align: center" v-show="orderReturnApply.status === 0">
        <el-button type="primary" size="small" @click="handleUpdateStatus(1)">确认退货</el-button>
        <el-button type="danger" size="small" @click="handleUpdateStatus(3)">拒绝退货</el-button>
      </div>
      <div style="margin-top:15px;text-align: center" v-show="orderReturnApply.status === 1">
        <el-button type="primary" size="small" @click="handleUpdateStatus(2)">确认收货</el-button>
      </div>
    </el-card>
  </div>
</template>

<style scoped>
.detail-container {
  position: absolute;
  left: 0;
  right: 0;
  width: 1080px;
  padding: 35px 35px 15px 35px;
  margin: 20px auto;
}

.standard-margin {
  margin-top: 15px;
}

.form-border {
  border-right: 1px solid #DCDFE6;
  border-bottom: 1px solid #DCDFE6;
  padding: 10px;
}

.form-container-border {
  border-left: 1px solid #DCDFE6;
  border-top: 1px solid #DCDFE6;
  margin-top: 15px;
}

.form-left-bg {
  background: #F2F6FC;
}
</style>
