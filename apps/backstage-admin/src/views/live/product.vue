<script setup lang="ts">
import { ref, onBeforeUnmount, onMounted } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage } from 'element-plus'
import { Search, Plus } from '@element-plus/icons-vue'
import {
  getLiveRoomListAPI,
  getLiveProductsByRoomAPI,
  attachProductAPI,
  type LiveRoom,
  type LiveProduct
} from '@/apis/live'

const { t } = useI18n()

const roomId = ref<number | undefined>()
const rooms = ref<LiveRoom[]>([])
const products = ref<LiveProduct[]>([])
const loading = ref(false)

const dialogVisible = ref(false)
const dialogLoading = ref(false)

let disposed = false
let roomsRequestId = 0
let productsRequestId = 0

onBeforeUnmount(() => {
  disposed = true
  roomsRequestId += 1
  productsRequestId += 1
})

const isValidRoomId = (id: number | undefined): id is number =>
  typeof id === 'number' && Number.isSafeInteger(id) && id > 0

const formData = ref({
  roomId: '',
  productId: '',
  price: '',
  discountPrice: '',
  stock: ''
})

const getRooms = async () => {
  const requestId = ++roomsRequestId
  try {
    const response = await getLiveRoomListAPI({ pageNum: 1, pageSize: 100 })
    if (disposed || requestId !== roomsRequestId) return
    rooms.value = (response.data.data || []).filter(room => isValidRoomId(room.id))
  } catch (error: unknown) {
    if (disposed || requestId !== roomsRequestId) return
    console.error('Failed to load live rooms:', error)
    ElMessage.error(t('liveMessages.loadRoomsFailed'))
  }
}

const handleSearch = async () => {
  if (!isValidRoomId(roomId.value)) {
    ElMessage.warning(t('liveMessages.selectRoom'))
    return
  }
  const requestId = ++productsRequestId
  loading.value = true
  try {
    const response = await getLiveProductsByRoomAPI(roomId.value)
    if (disposed || requestId !== productsRequestId) return
    products.value = response.data || []
  } catch (error: unknown) {
    if (disposed || requestId !== productsRequestId) return
    console.error('Failed to load live products:', error)
    ElMessage.error(t('liveMessages.loadProductsFailed'))
  } finally {
    if (!disposed && requestId === productsRequestId) loading.value = false
  }
}

const handleAdd = () => {
  if (!isValidRoomId(roomId.value)) {
    ElMessage.warning(t('liveMessages.selectRoom'))
    return
  }
  formData.value = {
    roomId: roomId.value.toString(),
    productId: '',
    price: '',
    discountPrice: '',
    stock: ''
  }
  dialogVisible.value = true
}

const validateNumericProductField = (value: string, isValid: (number: number) => boolean, message: string) => {
  const number = Number(value)
  if (value.trim() && isValid(number)) return true
  ElMessage.warning(t(message))
  return false
}

const validateProduct = () => {
  const productId = Number(formData.value.productId)
  const price = Number(formData.value.price)
  if (!isValidRoomId(productId)) {
    ElMessage.warning(t('liveMessages.validProductId'))
    return false
  }
  if (!validateNumericProductField(formData.value.price, value => Number.isSafeInteger(value) && value >= 0, 'liveMessages.validPrice')) return false
  if (!validateNumericProductField(formData.value.discountPrice, value => Number.isSafeInteger(value) && value >= 0 && value <= price, 'liveMessages.validDiscountPrice')) return false
  return validateNumericProductField(formData.value.stock, value => Number.isSafeInteger(value) && value >= 0, 'liveMessages.validStock')
}

const handleSubmit = async () => {
  if (dialogLoading.value || !validateProduct()) return
  dialogLoading.value = true
  try {
    await attachProductAPI(formData.value)
    if (disposed) return
    ElMessage.success(t('liveMessages.attachProductSuccess'))
    dialogVisible.value = false
    await handleSearch()
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to attach live product:', error)
    ElMessage.error(t('liveMessages.attachProductFailed'))
  } finally {
    if (!disposed) dialogLoading.value = false
  }
}

onMounted(() => {
  getRooms()
})

const formatTime = (time: string | undefined) => {
  if (!time) return '-'
  return time.replace('T', ' ').substring(0, 19)
}
</script>

<template>
  <div class="product-container">
    <el-card class="search-card">
      <el-form :inline="true" class="search-form">
        <el-form-item  :label="t('liveMessages.room')">
          <el-select v-model="roomId"  :placeholder="t('liveMessages.selectRoom')" @change="handleSearch">
            <el-option v-for="room in rooms" :key="room.id || 0" :label="room.roomName" :value="room.id || 0" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('liveMessages.search') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <div class="toolbar">
        <el-button type="primary" :icon="Plus" :disabled="!isValidRoomId(roomId)" @click="handleAdd">{{ t('liveMessages.attachProduct') }}</el-button>
      </div>

      <el-table v-loading="loading" :data="products" border stripe>
        <el-table-column prop="id"  :label="t('liveMessages.id')" width="80" />
        <el-table-column prop="productId"  :label="t('liveMessages.productId')" width="100" />
        <el-table-column prop="productName"  :label="t('liveMessages.productName')" min-width="150" />
        <el-table-column prop="price"  :label="t('liveMessages.price')" width="100">
          <template #default="{ row }">
            ${{ (row.price / 100).toFixed(2) }}
          </template>
        </el-table-column>
        <el-table-column prop="discountPrice"  :label="t('liveMessages.discountPrice')" width="120">
          <template #default="{ row }">
            ${{ (row.discountPrice / 100).toFixed(2) }}
          </template>
        </el-table-column>
        <el-table-column prop="stock"  :label="t('liveMessages.stock')" width="80" />
        <el-table-column prop="soldCount"  :label="t('liveMessages.sold')" width="80" />
        <el-table-column prop="createdAt"  :label="t('liveMessages.created')" width="180">
          <template #default="{ row }">
            {{ formatTime(row.createdAt) }}
          </template>
        </el-table-column>
      </el-table>
    </el-card>

    <el-dialog v-model="dialogVisible"  :title="t('liveMessages.attachProduct')" width="min(500px, calc(100vw - 32px))" :close-on-click-modal="false">
      <el-form v-loading="dialogLoading" :model="formData" label-width="120px">
        <el-form-item  :label="t('liveMessages.roomId')">
          <el-input v-model="formData.roomId" disabled />
        </el-form-item>
        <el-form-item  :label="t('liveMessages.productId')">
          <el-input v-model="formData.productId"  :placeholder="t('liveMessages.enterProductId')" />
        </el-form-item>
        <el-form-item  :label="t('liveMessages.price')">
          <el-input v-model="formData.price"  :placeholder="t('liveMessages.enterPriceCents')" />
        </el-form-item>
        <el-form-item  :label="t('liveMessages.discountPrice')">
          <el-input v-model="formData.discountPrice"  :placeholder="t('liveMessages.enterDiscountPriceCents')" />
        </el-form-item>
        <el-form-item  :label="t('liveMessages.stock')">
          <el-input v-model="formData.stock"  :placeholder="t('liveMessages.enterStock')" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="dialogLoading" @click="handleSubmit">{{ t('common.submit') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.product-container {
  padding: 20px;
}

.search-card {
  margin-bottom: 20px;
}

.table-card .toolbar {
  margin-bottom: 15px;
}
</style>