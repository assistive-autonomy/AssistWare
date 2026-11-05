function pick_and_place(target_object)

if(strcmp(target_object,'tea_cup'))
    [success,info] = func1(target_object);
    target_object = 'release_tea_cup';
    func2(target_object);
    params = subscribe_fr3_fast(target_object, "open");
    goal = sourcing(params);
end

if(strcmp(target_object,'tea_infuser'))
    [success,info] = func1(target_object);
    target_object = 'release_tea_infuser';
    func2(target_object);
    params = subscribe_fr3_fast(target_object, "open");
    goal = sourcing(params);
end