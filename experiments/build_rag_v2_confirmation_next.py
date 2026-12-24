"""Lock a fresh confirmation cohort from document blocks before retrieval tuning."""

from experiments.build_rag_v2_confirmation import build_suite


FACTS = {
    "kidney_slow": ("Tổn thương thận do đái tháo đường thường diễn tiến qua nhiều năm", [("niddk_kidney", 1108, 1)]),
    "kidney_filter": ("Thận tổn thương lọc kém và chất thải có thể tích tụ", [("niddk_kidney", 934, 1)]),
    "kidney_test": ("Nước tiểu tìm albumin và xét nghiệm máu đánh giá khả năng lọc", [("niddk_kidney", 2598, 2)]),
    "kidney_pressure": ("Đường huyết cao làm hại mạch máu ở thận và huyết áp cao cũng có thể làm hại thận", [("niddk_kidney", 1439, 3)]),
    "kidney_goals": ("Mục tiêu đường huyết và huyết áp giúp làm chậm hoặc phòng bệnh thận", [("niddk_kidney", 3045, 1)]),
    "kidney_a1c": ("A1C phản ánh trung bình đường huyết trong ba tháng", [("niddk_kidney", 3304, 2), ("niddk_tests", 4178, 1)]),
    "resistance_cell": ("Các tế bào cơ, mỡ và gan đáp ứng kém với insulin", [("niddk_prediabetes", 3974, 1)]),
    "resistance_glucose": ("Khi glucose khó vào tế bào, lượng glucose trong máu có thể tăng", [("niddk_prediabetes", 3974, 3)]),
    "resistance_silent": ("Kháng insulin và tiền đái tháo đường thường không có triệu chứng", [("niddk_prediabetes", 3811, 1)]),
    "resistance_test": ("Xét nghiệm trực tiếp kháng insulin chủ yếu dùng cho nghiên cứu", [("niddk_prediabetes", 4613, 2)]),
    "resistance_lifestyle": ("Lối sống lành mạnh và quản lý cân nặng là biện pháp phòng hoặc cải thiện", [("niddk_prediabetes", 6770, 1)]),
    "resistance_dpp": ("DPP quan sát giảm nguy cơ ở nhóm nguy cơ cao khi giảm 5% đến 7% cân nặng ban đầu", [("niddk_prediabetes", 7873, 1)]),
    "retina_light": ("Võng mạc cảm nhận ánh sáng và gửi tín hiệu để não xử lý", [("niddk_eye", 2651, 2)]),
    "retina_vessels": ("Đường huyết cao kéo dài có thể làm tổn thương các mạch nhỏ phía sau mắt", [("niddk_eye", 2038, 1)]),
    "eye_silent": ("Tổn thương mắt ban đầu thường không có dấu hiệu báo trước", [("niddk_eye", 1293, 1)]),
    "eye_exam": ("Khám mắt có giãn đồng tử cho phép quan sát vùng lớn hơn ở phía sau mắt", [("niddk_eye", 7061, 3)]),
    "retina_early": ("Mạch có thể yếu, phình hoặc rò trong giai đoạn không tăng sinh", [("niddk_eye", 2909, 2)]),
    "retina_progression": ("Khi bệnh nặng hơn, một số mạch đóng lại và mạch mới mọc", [("niddk_eye", 3058, 2)]),
    "eye_macula": ("Hoàng điểm cần cho đọc, lái xe và nhận diện khuôn mặt", [("niddk_eye", 3424, 1)]),
    "neuro_damage": ("Theo thời gian đường huyết và một số chất béo trong máu cao có thể làm tổn thương thần kinh", [("niddk_neuropathy", 393, 2)]),
    "neuro_peripheral": ("Thần kinh ngoại biên thường ảnh hưởng bàn chân, chân và đôi khi tay", [("niddk_neuropathy", 682, 1)]),
    "neuro_autonomic": ("Thần kinh tự chủ điều khiển nội tạng, nhịp tim và huyết áp", [("niddk_neuropathy", 933, 1)]),
    "neuro_unaware": ("Tổn thương tự chủ có thể gây khó nhận ra đường huyết thấp", [("niddk_neuropathy", 933, 2)]),
    "neuro_focal": ("Thể khu trú thường ảnh hưởng một dây thần kinh", [("niddk_neuropathy", 1187, 1)]),
    "neuro_proximal": ("Thể đoạn gần ảnh hưởng hông, mông hoặc đùi và thường ở một bên", [("niddk_neuropathy", 1474, 2)]),
    "test_fpg": ("FPG đo tại một thời điểm sau ít nhất tám giờ nhịn ăn", [("niddk_tests", 3887, 2)]),
    "test_random": ("Có triệu chứng thì xét nghiệm glucose huyết tương ngẫu nhiên có thể dùng mà không chờ nhịn ăn", [("niddk_tests", 5216, 2)]),
    "test_a1c": ("A1C phản ánh trung bình ba tháng và cho phép ăn uống trước xét nghiệm", [("niddk_tests", 4178, 3)]),
    "test_meter": ("Máy đo đường huyết mua dùng tại nhà không thể chẩn đoán đái tháo đường", [("niddk_tests", 597, 2)]),
    "test_challenge": ("Sàng lọc glucose thai kỳ lấy mẫu một giờ sau uống glucose và không cần nhịn ăn", [("niddk_tests", 5431, 4)]),
    "test_ogtt": ("OGTT có bước nhịn ăn và lấy mẫu lần sau hai giờ", [("niddk_tests", 6152, 4)]),
    "hypo_severe": ("Hạ đường huyết nặng là mức người bệnh không thể tự xử trí", [("niddk_hypoglycemia", 1359, 1)]),
    "hypo_glucagon": ("Glucagon là hormone làm tăng đường huyết và được dùng trong hạ đường huyết nặng", [("niddk_hypoglycemia", 8381, 2)]),
    "hypo_sleep": ("Hạ đường huyết khi ngủ có thể ảnh hưởng giấc ngủ dù không thức dậy", [("niddk_hypoglycemia", 2890, 1)]),
    "hypo_drug": ("Insulin và một số thuốc làm tăng insulin có thể hạ đường huyết", [("niddk_hypoglycemia", 3695, 1)]),
    "hypo_activity": ("Tăng vận động ngoài mức thường ngày có thể hạ đường huyết trong thời gian sau đó", [("niddk_hypoglycemia", 4745, 2)]),
    "activity_monitor": ("Hoạt động thể lực thường hạ đường huyết và nguồn nêu theo dõi trước, trong và ngay sau vận động", [("niddk_diet_activity", 9424, 2)]),
}

QUESTIONS = {
    "kidney_followup": [
        ("Liên hệ tổn thương mạch máu ở thận với hậu quả khi thận lọc chất thải kém.", "kidney_pressure", "kidney_filter"),
        ("Bệnh thận do đái tháo đường thường diễn tiến ra sao, và bác sĩ đánh giá bệnh bằng mẫu gì?", "kidney_slow", "kidney_test"),
        ("Vì sao quản lý đường huyết và huyết áp được nhắc tới cùng nhau trong tài liệu bảo vệ thận?", "kidney_pressure", "kidney_goals"),
        ("Trong chăm sóc thận do đái tháo đường, phân biệt thông tin của A1C và thông tin xét nghiệm nước tiểu.", "kidney_a1c", "kidney_test"),
        ("Xét nghiệm nước tiểu trong đánh giá bệnh thận do đái tháo đường tìm chất gì?", "kidney_test"),
        ("Khi khả năng lọc của thận giảm, nguồn mô tả chất thải thay đổi ra sao?", "kidney_filter"),
    ],
    "insulin_response": [
        ("Trong kháng insulin, đường huyết có thể tăng theo cơ chế nào dù người bệnh chưa nhận thấy triệu chứng?", "resistance_glucose", "resistance_silent"),
        ("Kháng insulin ảnh hưởng đáp ứng ở những tế bào nào, và xét nghiệm trực tiếp thường dùng trong bối cảnh nào?", "resistance_cell", "resistance_test"),
        ("Nếu kháng insulin thường không có biểu hiện rõ, nguồn vẫn nêu cách nào để phòng hoặc cải thiện?", "resistance_silent", "resistance_lifestyle"),
        ("Liên hệ lời khuyên quản lý cân nặng với kết quả của DPP ở người nguy cơ cao.", "resistance_lifestyle", "resistance_dpp"),
        ("Theo nguồn, xét nghiệm trực tiếp mức kháng insulin thường phục vụ mục đích gì?", "resistance_test"),
        ("Kháng insulin làm thay đổi cách tế bào cơ, mỡ và gan đáp ứng ra sao?", "resistance_cell"),
    ],
    "retina_progression": [
        ("Nối việc đường huyết cao làm tổn thương mạch phía sau mắt với vai trò của võng mạc trong thị giác.", "retina_vessels", "retina_light"),
        ("Vì sao chưa thấy mắt thay đổi vẫn có ý nghĩa khi bác sĩ khám mắt sau giãn đồng tử?", "eye_silent", "eye_exam"),
        ("Mạch ở võng mạc có thể thay đổi gì trong giai đoạn không tăng sinh, và giãn đồng tử giúp bác sĩ quan sát tổn thương như thế nào?", "retina_early", "eye_exam"),
        ("So sánh vai trò xử lý ánh sáng của võng mạc với những việc cần vùng hoàng điểm.", "retina_light", "eye_macula"),
        ("Điều gì xảy ra với các mạch mới trong bệnh võng mạc đái tháo đường tăng sinh?", "retina_progression"),
        ("Giãn đồng tử giúp bác sĩ quan sát phần nào của mắt?", "eye_exam"),
    ],
    "nerve_types": [
        ("Giải thích yếu tố chuyển hóa nào có thể làm hại thần kinh, rồi nêu vùng thường bị ảnh hưởng trong thể ngoại biên.", "neuro_damage", "neuro_peripheral"),
        ("So sánh nơi bị ảnh hưởng ở thể thần kinh ngoại biên với chức năng bị ảnh hưởng ở thể tự chủ.", "neuro_peripheral", "neuro_autonomic"),
        ("Thể khu trú và thể đoạn gần khác nhau thế nào về dây thần kinh hoặc vùng cơ thể liên quan?", "neuro_focal", "neuro_proximal"),
        ("Liên hệ tổn thương thần kinh tự chủ với khả năng nhận ra đường huyết thấp và ảnh hưởng khi điều đó xảy ra lúc ngủ.", "neuro_unaware", "hypo_sleep"),
        ("Thể thần kinh đoạn gần thường biểu hiện ở hông, mông hoặc đùi theo phân bố nào?", "neuro_proximal"),
        ("Nguồn dùng đặc điểm nào để mô tả tổn thương thần kinh khu trú?", "neuro_focal"),
    ],
    "test_preparation": [
        ("Bác sĩ cần so sánh xét nghiệm đường huyết lúc đói với xét nghiệm ngẫu nhiên khi người bệnh có triệu chứng. Khâu chuẩn bị khác ra sao?", "test_fpg", "test_random"),
        ("A1C và FPG khác nhau thế nào về khoảng thời gian phản ánh đường huyết và việc nhịn ăn?", "test_a1c", "test_fpg"),
        ("So sánh thời điểm lấy mẫu và việc nhịn ăn giữa glucose challenge thai kỳ với OGTT.", "test_challenge", "test_ogtt"),
        ("Vì sao một lần tự đo ở nhà không thay vai trò chẩn đoán của xét nghiệm glucose huyết tương ngẫu nhiên mà bác sĩ chỉ định?", "test_meter", "test_random"),
        ("Máy đo đường huyết tự mua có xác định chẩn đoán đái tháo đường được không?", "test_meter"),
        ("Xét nghiệm glucose challenge thai kỳ lấy mẫu bao lâu sau khi uống dung dịch glucose?", "test_challenge"),
    ],
    "hypoglycemia_education": [
        ("Nguồn phân biệt hạ đường huyết nặng bằng khả năng tự xử trí ra sao, và glucagon làm gì trong bối cảnh đó?", "hypo_severe", "hypo_glucagon"),
        ("Vì sao người dùng một số thuốc có thể hạ đường huyết, và nguồn nêu theo dõi đường huyết lúc nào quanh buổi vận động?", "hypo_drug", "activity_monitor"),
        ("Giải thích vì sao một đợt đường huyết thấp có thể ảnh hưởng giấc ngủ dù người bệnh không nhận ra, và nêu vai trò của insulin trong nguy cơ hạ đường huyết.", "hypo_sleep", "hypo_drug"),
        ("So sánh ảnh hưởng của tăng vận động đối với đường huyết với hướng tác dụng của glucagon trong tình huống nặng.", "hypo_activity", "hypo_glucagon"),
        ("Nguồn định nghĩa hạ đường huyết nặng dựa vào tiêu chí nào?", "hypo_severe"),
        ("Nguồn nói hạ đường huyết khi ngủ có thể ảnh hưởng gì nếu người bệnh không thức dậy?", "hypo_sleep"),
    ],
}


if __name__ == "__main__":
    build_suite("confirmation_v2", "confirm2", "v2-vi-reviewed4", QUESTIONS, FACTS,
                {"kidney_followup", "insulin_response"}, distinct_passages=True)
