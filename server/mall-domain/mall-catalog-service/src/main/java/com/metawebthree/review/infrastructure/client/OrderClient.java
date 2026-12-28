package com.metawebthree.review.infrastructure.client;

import com.metawebthree.common.exception.BusinessException;
import com.metawebthree.common.enums.ResponseStatus;
import com.metawebthree.common.generated.rpc.*;
import org.apache.dubbo.config.annotation.DubboReference;
import org.springframework.stereotype.Component;

@Component
public class OrderClient {

    @DubboReference(check = false, lazy = true)
    private OrderService orderService;

    /**
     * Get order by ID
     * @param orderId order ID
     * @return OrderDTO
     */
    public OrderDTO getOrderById(Long orderId) {
        GetOrderByIdRequest request = GetOrderByIdRequest.newBuilder()
                .setOrderId(orderId)
                .build();
        
        try {
            GetOrderByIdResponse response = orderService.getOrderById(request);
            return response.hasOrder() ? response.getOrder() : null;
        } catch (Exception e) {
            throw new BusinessException(ResponseStatus.SYSTEM_ERROR, "Failed to query order: " + e.getMessage());
        }
    }
}