import { reactive, computed, onBeforeUnmount, onMounted, type Ref, watch } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import type { FormInstance } from 'element-plus'
import { getProductAttributeCategoryListAPI as fetchProductAttrCateList } from '@/apis/productAttrCate'
import { getProductAttributeListAPI } from '@/apis/productAttr'
import type { PmsProductParam } from '@/types/product'
import type { ElSelectDataVo } from '@/types/common'
import type { PmsProductAttribute, ProductAttrPicVo, ProductAttrVo, ProductParamVo } from '@/types/productAttr'
import type { PmsSkuStock } from '@/types/skuStock'
import { useI18n } from 'vue-i18n'

export const useProductAttrDetail = (isEdit: boolean, emit: (event: 'prev-step' | 'next-step') => void, compProductParam: Ref<PmsProductParam>, productAttrForm: Ref<FormInstance | undefined>) => {
  const { t } = useI18n()
  let productAttrRequestId = 0
  const handleConfirmationError = (error: unknown, action: string) => {
    if (error === 'cancel' || error === 'close') return
    console.error(`Failed to ${action}:`, error)
    ElMessage.error(t('message.operationFailed'))
  }
const state = reactive({
  
  hasEditCreated: false,
  
  productAttributeCategoryOptions: [] as ElSelectDataVo[],
  
  selectProductAttr: [] as ProductAttrVo[],
  
  selectProductParam: [] as ProductParamVo[],
  
  selectProductAttrPics: [] as ProductAttrPicVo[],
  
  addProductAttrValue: '',
  
  activeHtmlName: 'pc'
})


const productId = computed(() => {
  return compProductParam.value.id
})


watch(productId, () => {
  if (isEdit) handleEditCreated()
})


const getProductAttrCateList = async () => {
  try {
    const res = await fetchProductAttrCateList({ pageNum: 1, pageSize: 100 })
    state.productAttributeCategoryOptions = (res.data.list ?? []).map(item => ({
      label: item.name,
      value: item.id!
    }))
  } catch (error: unknown) {
    console.error('Failed to load product attribute categories:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

onMounted(() => {
  void getProductAttrCateList()
})

onBeforeUnmount(() => {
  productAttrRequestId += 1
})


const hasAttrPic = computed(() => {
  if (state.selectProductAttrPics.length < 1) {
    return false
  }
  return true
})



const selectProductPics = computed({
  get: function () {
    const pics: string[] = []
    if (!compProductParam.value.pic || compProductParam.value.pic === '') {
      return pics
    }
    pics.push(compProductParam.value.pic)
    if (!compProductParam.value.albumPics || compProductParam.value.albumPics === '') {
      return pics
    }
    const albumPics = compProductParam.value.albumPics.split(',')
    pics.push(...albumPics)
    return pics
  },
  set: function (newValue) {
    if (!newValue || newValue.length === 0) {
      compProductParam.value.pic = undefined
      compProductParam.value.albumPics = undefined
    } else {
      compProductParam.value.pic = newValue[0]
      compProductParam.value.albumPics = ''
      if (newValue.length > 1) {
        for (let i = 1; i < newValue.length; i++) {
          compProductParam.value.albumPics += newValue[i]
          if (i !== newValue.length - 1) {
            compProductParam.value.albumPics += ','
          }
        }
      }
    }
  }
})



const handleEditCreated = () => {
  if (compProductParam.value.productAttributeCategoryId) {
    handleProductAttrChange(compProductParam.value.productAttributeCategoryId)
  }
  state.hasEditCreated = true
}


const buildSelectProductAttr = (list: PmsProductAttribute[]): ProductAttrVo[] =>
  list.map((item, i) => {
    let options: string[] | undefined = []
    let values: string[] = []
    if (isEdit) {
      if (item.handAddStatus === 1) {
        options = getEditAttrOptions(item.id!)
      }
      values = getEditAttrValues(i)
    }
    return {
      id: item.id,
      name: item.name,
      handAddStatus: item.handAddStatus,
      inputList: item.inputList,
      values,
      options
    }
  })

const buildSelectProductParam = (list: PmsProductAttribute[]): ProductParamVo[] =>
  list.map(item => ({
    id: item.id,
    name: item.name,
    value: isEdit ? getEditParamValue(item.id!) : undefined,
    inputType: item.inputType,
    inputList: item.inputList
  }))






const fetchProductAttrList = async (type: number, categoryId: number) => {
  const res = await getProductAttributeListAPI(categoryId, { pageNum: 1, pageSize: 100, type })
  return res.data.list ?? []
}


const getEditAttrOptions = (id: number) => {
  const attrValueList = compProductParam.value.productAttributeValueList
  return attrValueList?.find(item => item.productAttributeId === id)?.value?.split(',')
}


const getEditAttrValues = (index: number) => {
  const skuList = compProductParam.value.skuStockList!
  const values = new Set<string>()
  for (let i = 0; i < skuList.length; i++) {
    const sku = skuList[i]
    const spData = JSON.parse(sku!.spData!)
    if (spData && spData.length > index) {
      values.add(spData[index].value)
    }
  }
  return Array.from(values)
}


const getEditParamValue = (id: number) => {
  return compProductParam.value.productAttributeValueList?.find(item => item.productAttributeId === id)?.value
}

const handleProductAttrChange = async (value: number) => {
  const requestId = ++productAttrRequestId
  try {
    const [attributes, parameters] = await Promise.all([
      fetchProductAttrList(0, value),
      fetchProductAttrList(1, value)
    ])
    if (requestId !== productAttrRequestId) return
    state.selectProductAttr = buildSelectProductAttr(attributes)
    state.selectProductParam = buildSelectProductParam(parameters)
    if (isEdit) refreshProductAttrPics()
  } catch (error: unknown) {
    if (requestId !== productAttrRequestId) return
    console.error('Failed to load product attributes:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const getInputListArr = (inputList: string) => {
  return inputList.split(',')
}

const showAttrWarning = (message: string) => {
  ElMessage({ message, type: 'warning', duration: 1000 })
}

const handleAddProductAttrValue = (idx: number) => {
  const options = state.selectProductAttr[idx]!.options
  if (state.addProductAttrValue == null || state.addProductAttrValue == '') {
    showAttrWarning(t('pms.productAttr.valueRequired'))
    return
  }
  if (options!.indexOf(state.addProductAttrValue) !== -1) {
    showAttrWarning(t('pms.productAttr.valueDuplicate'))
    return
  }
  options?.push(state.addProductAttrValue)
  state.addProductAttrValue = ''
}

const handleRemoveProductAttrValue = (idx: number, index: number) => {
  state.selectProductAttr[idx]?.options?.splice(index, 1)
}

const getProductSkuSp = (row: PmsSkuStock, index: number) => {
  const spData = JSON.parse(row.spData!)
  if (spData != null && index < spData.length) {
    return spData[index].value
  } else {
    return null
  }
}

const handleRefreshProductSkuList = async () => {
  try {
    await ElMessageBox.confirm(t('product.confirmRefreshSku'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    refreshProductAttrPics()
    refreshProductSkuList()
  } catch (error: unknown) {
    handleConfirmationError(error, 'refresh product SKU list')
  }
}

const syncSkuPrice = () => {
  const skuStockList = compProductParam.value.skuStockList
  if (!skuStockList || skuStockList.length === 0) return
  let tempSkuList: PmsSkuStock[] = []
  tempSkuList = tempSkuList.concat(tempSkuList, skuStockList)
  const price = skuStockList[0]!.price
  for (let i = 0; i < tempSkuList.length; i++) {
    tempSkuList[i]!.price = price
  }
  compProductParam.value.skuStockList = []
  compProductParam.value.skuStockList = compProductParam.value.skuStockList.concat(compProductParam.value.skuStockList, tempSkuList)
}

const syncSkuStock = () => {
  const skuStockList = compProductParam.value.skuStockList
  if (!skuStockList || skuStockList.length === 0) return
  let tempSkuList: PmsSkuStock[] = []
  tempSkuList = tempSkuList.concat(tempSkuList, skuStockList)
  const stock = skuStockList[0]!.stock
  const lowStock = skuStockList[0]!.lowStock
  for (let i = 0; i < tempSkuList.length; i++) {
    tempSkuList[i]!.stock = stock
    tempSkuList[i]!.lowStock = lowStock
  }
  compProductParam.value.skuStockList = []
  compProductParam.value.skuStockList = compProductParam.value.skuStockList.concat(compProductParam.value.skuStockList, tempSkuList)
}

const handleSyncProductSkuPrice = async () => {
  try {
    await ElMessageBox.confirm(t('product.confirmSyncPrice'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    syncSkuPrice()
  } catch (error: unknown) {
    handleConfirmationError(error, 'sync product SKU prices')
  }
}

const handleSyncProductSkuStock = async () => {
  try {
    await ElMessageBox.confirm(t('product.confirmSyncStock'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    syncSkuStock()
  } catch (error: unknown) {
    handleConfirmationError(error, 'sync product SKU stock')
  }
}

type SkuSpPair = { key: string; value: string | undefined }

const makeSkuPair = (attr: ProductAttrVo, index: number): SkuSpPair => ({
  key: attr.name,
  value: attr.values![index]
})

const pushSkuCombination = (skuList: PmsSkuStock[], pairs: SkuSpPair[]) => {
  skuList.push({ spData: JSON.stringify(pairs) })
}

const fillSkuListForOneAttr = (skuList: PmsSkuStock[], attr0: ProductAttrVo) => {
  for (let i = 0; i < attr0.values!.length; i++) {
    pushSkuCombination(skuList, [makeSkuPair(attr0, i)])
  }
}

const fillSkuListForTwoAttrs = (skuList: PmsSkuStock[], attr0: ProductAttrVo, attr1: ProductAttrVo) => {
  for (let i = 0; i < attr0.values!.length; i++) {
    if (attr1.values!.length === 0) {
      pushSkuCombination(skuList, [makeSkuPair(attr0, i)])
      continue
    }
    for (let j = 0; j < attr1.values!.length; j++) {
      pushSkuCombination(skuList, [makeSkuPair(attr0, i), makeSkuPair(attr1, j)])
    }
  }
}

const appendThirdAttrSkus = (skuList: PmsSkuStock[], pairs: SkuSpPair[], attr2: ProductAttrVo) => {
  if (attr2.values!.length === 0) {
    pushSkuCombination(skuList, pairs)
    return
  }
  for (let k = 0; k < attr2.values!.length; k++) {
    pushSkuCombination(skuList, [...pairs, makeSkuPair(attr2, k)])
  }
}

const fillSkuListForThreeAttrs = (
  skuList: PmsSkuStock[],
  attr0: ProductAttrVo,
  attr1: ProductAttrVo,
  attr2: ProductAttrVo
) => {
  for (let i = 0; i < attr0.values!.length; i++) {
    if (attr1.values!.length === 0) {
      pushSkuCombination(skuList, [makeSkuPair(attr0, i)])
      continue
    }
    for (let j = 0; j < attr1.values!.length; j++) {
      appendThirdAttrSkus(skuList, [makeSkuPair(attr0, i), makeSkuPair(attr1, j)], attr2)
    }
  }
}

const refreshProductSkuList = () => {
  compProductParam.value.skuStockList = []
  const skuList = compProductParam.value.skuStockList
  const attrs = state.selectProductAttr
  if (attrs.length === 1) {
    fillSkuListForOneAttr(skuList, attrs[0]!)
  } else if (attrs.length === 2) {
    fillSkuListForTwoAttrs(skuList, attrs[0]!, attrs[1]!)
  } else {
    fillSkuListForThreeAttrs(skuList, attrs[0]!, attrs[1]!, attrs[2]!)
  }
}

const refreshProductAttrPics = () => {
  state.selectProductAttrPics = []
  if (state.selectProductAttr && state.selectProductAttr.length >= 1) {
    const values = state.selectProductAttr[0]!.values!
    for (let i = 0; i < values.length; i++) {
      let pic = undefined
      if (isEdit) {
        
        pic = getProductSkuPic(values[i]!)
      }
      state.selectProductAttrPics.push({ name: values[i], pic: pic })
    }
  }
}


const getProductSkuPic = (name: string) => {
  return compProductParam.value.skuStockList?.find(item => {
    const spData = JSON.parse(item.spData!)
    return name === spData[0].value
  })?.pic
}


const mergeProductAttrValue = () => {
  compProductParam.value.productAttributeValueList = []
  for (let i = 0; i < state.selectProductAttr.length; i++) {
    const attr = state.selectProductAttr[i]!
    if (attr.handAddStatus === 1 && attr.options != null && attr.options.length > 0) {
      compProductParam.value.productAttributeValueList.push({
        productAttributeId: attr.id,
        value: getOptionStr(attr.options)
      })
    }
  }
  for (let i = 0; i < state.selectProductParam.length; i++) {
    const param = state.selectProductParam[i]!
    compProductParam.value.productAttributeValueList.push({
      productAttributeId: param.id,
      value: param.value
    })
  }
}


const mergeProductAttrPics = () => {
  for (let i = 0; i < state.selectProductAttrPics.length; i++) {
    const skuStockList = compProductParam.value.skuStockList!
    for (let j = 0; j < skuStockList.length; j++) {
      const spData = JSON.parse(skuStockList[j]!.spData!)
      if (spData[0].value === state.selectProductAttrPics[i]!.name) {
        skuStockList[j]!.pic = state.selectProductAttrPics[i]!.pic
      }
    }
  }
}

const getOptionStr = (arr: string[]) => {
  let str = ''
  for (let i = 0; i < arr.length; i++) {
    str += arr[i]
    if (i != arr.length - 1) {
      str += ','
    }
  }
  return str
}

const handleRemoveProductSku = (index: number) => {
  const list = compProductParam.value.skuStockList!
  if (list.length === 1) {
    list.pop()
  } else {
    list.splice(index, 1)
  }
}

const getParamInputList = (inputList: string) => {
  return inputList.split(',')
}

const handlePrev = () => {
  emit('prev-step')
}

const handleNext = () => {
  mergeProductAttrValue()
  mergeProductAttrPics()
  emit('next-step')
}

  return {
    t,
    state,
    productId,
    getProductAttrCateList,
    hasAttrPic,
    selectProductPics,
    handleEditCreated,
    buildSelectProductAttr,
    buildSelectProductParam,
    getEditAttrOptions,
    getEditAttrValues,
    getEditParamValue,
    handleProductAttrChange,
    getInputListArr,
    showAttrWarning,
    handleAddProductAttrValue,
    handleRemoveProductAttrValue,
    getProductSkuSp,
    handleRefreshProductSkuList,
    syncSkuPrice,
    syncSkuStock,
    handleSyncProductSkuPrice,
    handleSyncProductSkuStock,
    makeSkuPair,
    pushSkuCombination,
    fillSkuListForOneAttr,
    fillSkuListForTwoAttrs,
    appendThirdAttrSkus,
    fillSkuListForThreeAttrs,
    refreshProductSkuList,
    refreshProductAttrPics,
    getProductSkuPic,
    mergeProductAttrValue,
    mergeProductAttrPics,
    getOptionStr,
    handleRemoveProductSku,
    getParamInputList,
    handlePrev,
    handleNext
  }
}
